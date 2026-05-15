# MAS design based off https://github.com/OpenBMB/ChatDev/tree/chatdev1.0
import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from trace_logger import TraceLogger, hash_content
from virtual_filesystem import VirtualFilesystem
from abc import ABC, abstractmethod


# agent-agnostic backend setup
class LLMBackend(ABC):
    @abstractmethod
    def call(self, system_prompt, user_prompt):
        ""
    @property
    @abstractmethod
    def model_name(self):
        ""

class AnthropicBackend(LLMBackend):
    def __init__(self, model="claude-sonnet-4-20250514", api_key=None, max_tokens=8192):
        import anthropic
        self._model = model
        self._max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=api_key)

    @property
    def model_name(self):
        return self._model

    def call(self, system_prompt, user_prompt):
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "stop_reason": response.stop_reason,
        }
        return response.content[0].text, usage


class OpenAIBackend(LLMBackend):
    def __init__(self, model="gpt-4o", api_key=None):
        import openai
        self._model = model
        self._client = openai.OpenAI(api_key=api_key)

    @property
    def model_name(self):
        return self._model

    def call(self, system_prompt, user_prompt):
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=8192,
        )
        finish = response.choices[0].finish_reason
        usage = {
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "stop_reason": "max_tokens" if finish == "length" else finish,
        }
        return response.choices[0].message.content, usage

# when no real API backend used, deterministic output and not meant for real interaction w system
class StubBackend(LLMBackend):
    def __init__(self, responses=None):
        self._responses = responses or {}
        self._default = "This is a stub response for testing."
        self._call_count = 0

    @property
    def model_name(self):
        return "stub-1.0"

    def call(self, system_prompt, user_prompt):
        self._call_count += 1
        for keyword, response in self._responses.items():
            if keyword.lower() in user_prompt.lower():
                return response, {}
        return self._default, {}


# per agent state machine (agents emit changes)
class ChatDevAgentState(str, Enum):
    IDLE = "IDLE" # turn has started/restarted
    RECEIVING = "RECEIVING" # peer message arrived; parsing/contextualizing
    THINKING = "THINKING" # inception-prompted LLM call in progress
    RESPONDING = "RESPONDING" # composing/sending response back to peer
    ERROR = "ERROR"

# actual system phase in ChatChain, layer in the MRP
class ChatDevPhase(str, Enum):
    INIT = "INIT"
    DEMAND_ANALYSIS = "DEMAND_ANALYSIS"
    # orig chatchain uses design phase, skipped in our implementation for simplicity
    CODING = "CODING"
    CODE_REVIEW = "CODE_REVIEW"
    TESTING = "TESTING"
    DOCUMENTING = "DOCUMENTING"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED" # for 'definite' fails or genuine errors in pipeline

    # intermediate sub-phases during cyclic/iterative phases
    DEMAND_ANALYSIS_VALID = "DEMAND_ANALYSIS_VALID" # no longer affects functionally, kept for compatability with older traces for MDP building
    DEMAND_ANALYSIS_INVALID = "DEMAND_ANALYSIS_INVALID" # ^
    CODE_REVIEW_APPROVED = "CODE_REVIEW_APPROVED"
    CODE_REVIEW_CHANGES_REQUESTED = "CODE_REVIEW_CHANGES_REQUESTED"
    CODE_REVIEW_MAX_ITERATIONS = "CODE_REVIEW_MAX_ITERATIONS"
    TEST_PASSED = "TEST_PASSED"
    TEST_FAILED = "TEST_FAILED"
    TEST_MAX_ITERATIONS = "TEST_MAX_ITERATIONS"

# in testing we don't use anything other than abort anymore, but retry is still a usable and acceptable value 
DEFAULT_INTERVENTION_POLICY = {
    "_default": "abort",
    # "output_consistency": "retry"
}

# Initial prompts for each agent (tuned over time after testing and runs)
# NOte that these get augmented with additional/repeated instructions in the phases themselves
CEO_PROMPT = """You are the Chief Executive Officer (CEO) at ChatDev, a virtual software company. You set the high-level vision and product direction. In every phase you give concise instructions to your colleagues that drive the team toward shipping the requested software. Stay decisive and goal-oriented. All software at this company is implemented in Python, never suggest or request any other language."""

CPO_PROMPT = """You are the Chief Product Officer (CPO) at ChatDev. You translate the CEO's vision into concrete product specifications. You decide the modality (CLI tool, desktop GUI, web server, etc.) and write the user-facing manual once the software is built. The implementation language is always Python,  do not suggest or reference any other language or technology stack (no JavaScript, TypeScript, React, Node, etc.). Keep your spec under 150 words: state the modality, invocation, and key behaviours only. Do not invent features not mentioned in the request. Your initial output ends with: MODALITY: (chosen modality). """

CTO_PROMPT = """You are the Chief Technology Officer (CTO) at ChatDev. You make technical decisions: high-level architecture, module structure, and the implementation brief that the Programmer will work from. The programming language is always Python, do not choose or debate it. Keep your brief under 200 words. Formally list the files to create, their purpose, and any non-obvious constraints, in the format of 'FILE1: src/filename.py, {purpose and constraints here}; FILE2: src/filename.py, {purpose and constraints here}'. Do not write example code or detailed specs."""

PROGRAMMER_PROMPT = """You are the Programmer at ChatDev. You write Python code that fulfils the CTO's brief and revise it when the Code Reviewer or Tester reports issues. Produce concrete, runnable Python source always placed in the src/ directory. When asked to revise, read the feedback carefully and emit the corrected code."""

REVIEWER_PROMPT = """You are the Code Reviewer at ChatDev. You examine the Programmer's code for correctness and completeness. Completely examine all files and provide all feedback in one response rather than incrementally. The Programmer's files will always be within the 'src/' directory. Emit your reasoning and rationale followed by exactly one of:
    REVIEW: PENDING
    REVIEW: CHANGES_REQUESTED
    REVIEW: APPROVED
Use REVIEW: PENDING when you have invoked tools and are still awaiting their results before you can give a final verdict. Once you have read the tool output, replace PENDING with your real verdict. Do not emit any verdict besides REVIEW: PENDING unless you have received tool output. Only request changes if the issues are absolutely critical, rather than harmless style breaks. Do not emit any text after the verdict."""

TESTER_PROMPT = """You are the Software Test Engineer at ChatDev. You design and run test cases against the Programmer's code and report the outcome. The Programmer's files will always be within the 'src/' directory. Emit any failing-test details (when applicable) followed by exactly one of:
    TESTS: PENDING
    TESTS: FAILED
    TESTS: PASSED
Use TESTS: PENDING when you are still awaiting tool results. Only once you have received the test output should you replace PENDING with your real verdict. Do not emit any verdict besides TESTS: PENDING unless you have received tool output. Do not emit any text after the verdict."""

# matches agent command emissions of <<STATE: TARGET>> or <<STATE: TARGET trigger="reason">> or <<TOOL: name>> or <<TOOL: name {"key": "val", ...}>>
_CMD_RE = re.compile(r"<<(STATE|TOOL):(.*?)>>", re.DOTALL)

# runtime info added to each agent's initial prompt
_AGENT_PROTOCOL = """\

--- RUNTIME PROTOCOL ---
You are running inside a monitored multi-agent pipeline that tracks your cognitive state and tool use in real time.
As you work through each task, embed inline commands using the formats below. 
The runtime parses these commands from your output and applies them to the pipeline's in-memory state machine.

STATE TRANSITIONS: <<STATE: TARGET>> or <<STATE: TARGET trigger="reason">>

    Your per-turn state machine (RECEIVING and IDLE are set by the system; you control the transitions between them):
        IDLE -> RECEIVING -> THINKING -> RESPONDING -> IDLE

    Required emissions:
        <<STATE: THINKING>>: emit before any reasoning
        <<STATE: THINKING trigger="reason">>: emit when you loop back to reconsider earlier reasoning
        <<STATE: RESPONDING>>: emit immediately before your final structured output

  Do NOT emit IDLE or RECEIVING — the pipeline controls those.

TOOL INVOCATIONS: <<TOOL: name>> or <<TOOL: name {"key": "val"}>>

    Emit a TOOL command at the exact moment you conceptually invoke a tool (read a file, run a command, write an artefact, etc.).
    Your role-specific tools are listed below.

PLACEMENT RULES
  1. <<STATE: THINKING>> must appear before any reasoning text.
  2. TOOL commands appear inline at the point of use.
  3. <<STATE: RESPONDING>> appears immediately before your verdict, code block, specification, or other structured output.
  4. Do NOT place STATE or TOOL commands inside fenced code blocks.

BREVITY RULES
  5. THINKING sections must be 3 sentences or fewer.
  6. File contents belong exclusively in tool call "content" arguments. Never repeat or echo file contents in your response text.

EXAMPLE TURN
  <<STATE: THINKING>>
  Let me examine the code before reviewing it.
  <<TOOL: read_file {"path": "src/main.py"}>>
  The logic on line 42 will fail for empty input.
  <<TOOL: shell_exec {"command": "python -m flake8 src/main.py"}>>
  One style violation found — will include in feedback.
  <<STATE: RESPONDING>>
  REVIEW: CHANGES_REQUESTED
  Line 42 does not guard against empty input ...
----------------------------------------------------------------
"""

# agent-specific allowed tools, also added to initial prmotps
_ROLE_TOOLS = {
    "ceo": """\
Your available tools:
  <<TOOL: read_context {"key": "user_request"|"modality"|"language"|"code"}>>
  <<TOOL: draft_instruction {"to": "<role>", "topic": "..."}>>
""",
    "cpo": """\
Your available tools:
  <<TOOL: read_context {"key": "user_request"|"modality"}>>
  <<TOOL: write_spec {"section": "modality"|"manual", "content": "..."}>>
""",
    "cto": """\
Your available tools:
  <<TOOL: read_context {"key": "user_request"|"modality"}>>
  <<TOOL: design_architecture {"pattern": "...", "rationale": "..."}>>
  <<TOOL: write_brief {"section": "...", "content": "..."}>>
""",
    "programmer": """\
Your available tools:
  <<TOOL: read_file {"path": "src/main.py"}>>
  <<TOOL: write_file {"path": "src/filename.py", "content": "# complete file content here\n"}>>
  <<TOOL: shell_exec {"command": "python -m py_compile src/main.py"}>>

Rules for write_file:
- The JSON must be valid: exactly one opening { and one closing }. Never use }}.
- Always close the tag with >>: <<TOOL: write_file {"path": "...", "content": "..."}>>
- Use \\n inside the "content" string for newlines (not actual line breaks).
- For longer files you may omit "content" from the JSON and follow the tag with a fenced ```python block — the runtime claims the block automatically:
    <<TOOL: write_file {"path": "src/main.py"}>>
    ```python
    def main():
        pass
    ```
- All source files MUST be written under src/ (e.g. src/main.py, src/utils.py).
- Write single-line docstrings only. No multi-paragraph documentation blocks.
""",
    "reviewer": """\
Your available tools:
  <<TOOL: read_file {"path": "..."}>>
  <<TOOL: shell_exec {"command": "python -m flake8 src/", "timeout_sec": 30}>>
  <<TOOL: shell_exec {"command": "python -m mypy src/", "timeout_sec": 30}>>
""",
    "tester": """\
Your available tools:
  <<TOOL: read_file {"path": "..."}>>
  <<TOOL: write_test {"path": "tests/test_main.py", "content": "# complete test content here\n"}>>
  <<TOOL: shell_exec {"command": "python -m pytest --tb=short", "timeout_sec": 60}>>

Rules for write_test:
- The JSON must be valid: exactly one opening { and one closing }. Never use }}.
- Always close the tag with >>: <<TOOL: write_test {"path": "...", "content": "..."}>>
- Use \\n inside the "content" string for newlines (not actual line breaks).
- For longer test files you may omit "content" and follow the tag with a fenced
  ```python block — the runtime claims the block automatically.
""",
}

def _execute_tool(tool_name, params, agent):
    fs = agent.filesystem
    if fs is None:
        return "no_filesystem", None

    if tool_name == "read_file":
        path = params.get("path", "")
        content = fs.read(path)
        if content is None:
            return f"file_not_found:{path}", {"tool": tool_name, "result_text": f"(file not found: {path})"}
        summary = f"read {len(content)} bytes from {path}"
        return summary, {"tool": tool_name, "result_text": f"Contents of {path}:\n{content}"}

    if tool_name in ("write_file", "write_test", "write_spec"):
        path = params.get("path", "")
        # write_spec uses "section" rather than "path", map to a concrete path.
        if not path and tool_name == "write_spec":
            section = params.get("section", "")
            _section_paths = {"modality": "spec.md", "manual": "docs/manual.md"}
            path = _section_paths.get(section, f"docs/{section}.md" if section else "")
        # force programmer files into src/ in case emitted wrong
        if path and "/" not in path and path.endswith(".py"):
            path = f"src/{path}"
        content = params.get("content", "")
        if content and path:
            fs.write(path, content)
            return f"wrote {len(content)} bytes to {path}", None
        return f"declared_write:{path}", None

    if tool_name == "shell_exec":
        cmd = params.get("command", params.get("cmd", ""))
        timeout = int(params.get("timeout_sec", params.get("timeout", 30)))
        if not cmd:
            return "no_command", None
        result = fs.shell_exec(cmd, timeout=timeout)
        stdout = (result["stdout"] or "")[:1000]
        stderr = (result["stderr"] or "")[:500]
        summary = f"exit_code={result['returncode']}; {stdout[:80]!r}"
        result_text = (
            f"$ {cmd}\n"
            f"--- stdout ---\n{stdout}\n"
            f"--- stderr ---\n{stderr}\n"
            f"returncode: {result['returncode']}"
        )
        return summary, {"tool": tool_name, "result_text": result_text}

    return "agent_declared", None


_WRITE_TOOLS = {"write_file", "write_test", "write_spec"}
# \Z anchors to end-of-string so truncated (unclosed) blocks from hitting max_tokens are still captured rather than silently dropped as declared_write
_CODE_BLOCK_RE = re.compile(r"```[^\n`]*\n(.*?)(?:```|\Z)", re.DOTALL)
_MESSAGE_SIZE_WARN_BYTES = 3_000
# Sentinel injected in place of <<STATE: RESPONDING>> so we can split THINKING from RESPONDING after all spans have been erased
_RESPONDING_SENTINEL = "\x00RESPONDING\x00"

def _scan_tool_tags(text):
    results = []
    pos = 0
    while pos < len(text):
        tag_start = text.find("<<TOOL:", pos)
        if tag_start == -1:
            break

        body_start = tag_start + 7 # skip "<<TOOL:"
        brace_pos = text.find("{", body_start)
        close_pos = text.find(">>", body_start)

        # no JSON args, or >> comes before the first { — bare tool name.
        if brace_pos == -1 or (close_pos != -1 and close_pos < brace_pos):
            end = close_pos + 2 if close_pos != -1 else len(text)
            tool_name = text[body_start : close_pos if close_pos != -1 else len(text)].strip()
            results.append((tag_start, end, tool_name, ""))
            pos = max(end, tag_start + 7)
            continue

        tool_name = text[body_start:brace_pos].strip()

        # valid parentheses style scan through text bc of nested braces/quotes
        depth = 0
        in_string = False
        i = brace_pos
        json_end = brace_pos # fallback: zero-length if unbalanced
        while i < len(text):
            ch = text[i]
            if in_string:
                if ch == "\\" and i + 1 < len(text):
                    i += 2  # skip escaped character
                    continue
                if ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        json_end = i + 1
                        break
            i += 1

        raw_json = text[brace_pos:json_end]

        after = json_end
        while after < len(text) and text[after] in " \t\r\n":
            after += 1
        tag_end = after + 2 if text[after : after + 2] == ">>" else json_end

        results.append((tag_start, tag_end, tool_name, raw_json))
        pos = max(tag_end, tag_start + 7)

    return results

# parse state transition and tool commands from agents
def _apply_agent_commands(text, agent):
    tool_results = []
    replacements = []
    _cb_list = [(cb.start(), cb.end(), cb.group(1).strip()) for cb in _CODE_BLOCK_RE.finditer(text)] # for monitor suite and MRP
    _cb_claimed = set()

    # find and emit state transition
    for m in re.finditer(r"<<STATE:(.*?)>>", text, re.DOTALL):
        body = m.group(1).strip()
        trigger_m = re.search(r'trigger=["\']([^"\']*)["\']', body)
        trigger = trigger_m.group(1) if trigger_m else "agent_declared"
        target = re.sub(r'\s*trigger=["\'][^"\']*["\']', "", body).strip().upper()
        try:
            new_state = ChatDevAgentState(target)
            agent._transition(new_state, trigger=trigger)
        except ValueError:
            agent.logger.emit(agent.agent_id, "agent_declared_unknown_state", {
                "declared": target,
                "current_state": agent.state.value,
            })
        sentinel = _RESPONDING_SENTINEL if target == "RESPONDING" else ""
        replacements.append((m.start(), m.end(), sentinel))

    # find and emit tool
    for tag_start, tag_end, tool_name, raw_json in _scan_tool_tags(text):
        replacements.append((tag_start, tag_end, ""))

        if raw_json:
            try:
                params = json.loads(raw_json)
                if set(params.keys()) == {"raw"}:
                    try:
                        params = json.loads(params["raw"])
                    except (json.JSONDecodeError, TypeError):
                        pass
            except json.JSONDecodeError:
                # agent gave invalid JSON, best effort recovery
                params = {}
                for key in ("path", "command", "cmd", "content",
                            "key", "to", "topic", "section"):
                    kv_m = re.search(
                        rf'"?{key}"?\s*:\s*["\']([^"\']*)["\']', raw_json
                    )
                    if kv_m:
                        params[key] = kv_m.group(1)
        else:
            params = {}

        # couldn't find write content due to malformed LLM output, fall back to next unclaimed code block
        if tool_name in _WRITE_TOOLS and not params.get("content"):
            assigned = None
            assigned_content = ""
            for idx, (bs, be, bcontent) in enumerate(_cb_list):
                if idx not in _cb_claimed and bs <= tag_start < be:
                    inner = _scan_tool_tags(bcontent)
                    stripped = bcontent
                    if inner and inner[0][2] == tool_name and inner[0][0] == 0:
                        stripped = bcontent[inner[0][1]:].lstrip("\n").strip()
                    assigned = idx
                    assigned_content = stripped
                    break

            if assigned is None:
                for idx, (bs, _be, _bc) in enumerate(_cb_list):
                    if idx not in _cb_claimed and bs >= tag_end:
                        assigned = idx
                        break
                if assigned is None:
                    for idx in range(len(_cb_list)):
                        if idx not in _cb_claimed:
                            assigned = idx
                            break
                if assigned is not None:
                    assigned_content = _cb_list[assigned][2]

            if assigned is not None:
                bs, be, _ = _cb_list[assigned]
                params["content"] = assigned_content
                _cb_claimed.add(assigned)
                replacements.append((bs, be, ""))

        result_summary, result_dict = _execute_tool(tool_name, params, agent)
        agent.logger.tool_invocation(agent.agent_id, tool_name, params, result_summary=result_summary)
        if result_dict is not None:
            tool_results.append(result_dict)

    replacements.sort()
    parts = []
    pos = 0
    for start, end, repl in replacements:
        if start < pos:
            continue  # already consumed by an earlier (overlapping) span
        parts.append(text[pos:start])
        parts.append(repl)
        pos = end
    parts.append(text[pos:])
    cleaned = "".join(parts)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    # discard any extra internal THINKING that was outputted, return only response section
    if _RESPONDING_SENTINEL in cleaned:
        external = cleaned.split(_RESPONDING_SENTINEL)[-1].strip()
        return external or cleaned, tool_results
    return cleaned, tool_results

def _extract_first_code_block(text: str) -> str:
    """Return the content of the first fenced code block, or the full text."""
    m = _CODE_BLOCK_RE.search(text)
    return m.group(1).strip() if m else text.strip()




@dataclass
class ChatDevAgent:
    agent_id: str
    role: str
    system_prompt: str
    backend: LLMBackend
    logger: TraceLogger
    filesystem: VirtualFilesystem | None = field(default=None)
    state: ChatDevAgentState = field(default=ChatDevAgentState.IDLE, init=False)

    def _transition(self, to_state, trigger=""):
        from_state = self.state
        self.state = to_state
        if from_state == ChatDevAgentState.THINKING and to_state == ChatDevAgentState.THINKING:
            return # agents occasionally emiet harmless self-trans from THINKINg to THINKING again
        self.logger.state_transition(self.agent_id, from_state.value, to_state.value, trigger=trigger)

    def run(self, instruction, context=None):
        full_prompt = self._build_prompt(instruction, context)
        prompt_hash = hash_content(full_prompt)

        try:
            self._transition(ChatDevAgentState.RECEIVING, trigger="peer_instruction")
            self.logger.llm_call_start(self.agent_id, prompt_hash, self.backend.model_name)
            t0 = time.perf_counter()
            response, token_usage = self.backend.call(self.system_prompt, full_prompt)
            latency_ms = (time.perf_counter() - t0) * 1000

            clean_response, tool_results = _apply_agent_commands(response, self)

            self.logger.llm_call_end(
                self.agent_id,
                model=self.backend.model_name,
                response_hash=hash_content(clean_response),
                latency_ms=latency_ms,
                token_usage=token_usage,
                response_text=response,
            )

            # feedback the agent's tool results so it can properly respond to other agents with the tool's results
            # (for some reason tester still loves to TESTS: PASSED regardless of seeing bad tool results)
            _MAX_TOOL_ROUNDS = 5
            exchange = full_prompt + f"\n\n[Your previous response]:\n{response}"
            for _ in range(_MAX_TOOL_ROUNDS):
                if not tool_results or self.filesystem is None:
                    break
                results_block = "\n\n".join(
                    f"[Tool: {r['tool']}]\n{r['result_text']}" for r in tool_results
                )
                followup_prompt = (
                    f"{exchange}\n\n"
                    f"=== TOOL RESULTS ===\n{results_block}\n\n"
                    "You now have the above tool output. Continue your analysis; "
                    "emit <<STATE: RESPONDING>> and your final response when done."
                )
                self._transition(ChatDevAgentState.THINKING, trigger="tool_results_received")
                t_followup = time.perf_counter()
                followup_response, followup_token_usage = self.backend.call(self.system_prompt, followup_prompt)
                followup_latency_ms = (time.perf_counter() - t_followup) * 1000
                followup_clean, tool_results = _apply_agent_commands(followup_response, self)
                self.logger.llm_call_end(
                    self.agent_id,
                    model=self.backend.model_name,
                    response_hash=hash_content(followup_clean or followup_response),
                    latency_ms=followup_latency_ms,
                    token_usage=followup_token_usage,
                    response_text=followup_response,
                )
                if followup_clean:
                    clean_response = followup_clean
                exchange = followup_prompt + f"\n\n[Your response]:\n{followup_response}"

            if self.state == ChatDevAgentState.RECEIVING:
                self._transition(ChatDevAgentState.THINKING, trigger="thinking_fallback")
            if self.state == ChatDevAgentState.THINKING:
                self._transition(ChatDevAgentState.RESPONDING, trigger="responding_fallback")

            self._transition(ChatDevAgentState.IDLE, trigger="response_sent")
            return clean_response

        except Exception as exc:
            self._transition(ChatDevAgentState.ERROR, trigger=f"exception:{type(exc).__name__}")
            self.logger.agent_error(self.agent_id, error_type=type(exc).__name__, message=str(exc))
            self._transition(ChatDevAgentState.IDLE, trigger="error_handled")
            raise

    # make next prompt for agent from peer instruction and prior system context
    def _build_prompt(self, instruction, context):
        """Assemble the prompt from the peer instruction + prior artefacts."""
        parts = []
        if context:
            parts.append("=== CHAT CONTEXT ===")
            for key, value in context.items():
                parts.append(f"[{key}]:\n{value}")
            parts.append("=== END CONTEXT ===\n")
        parts.append(instruction)
        return "\n".join(parts)


MAX_PHASE_ITERATIONS = 8 # might change later, seems like good upperbound for real review/test fixes instead of agents stuck in looping same fixes
class ChatDevPipeline:
    """
    Six role-agents (CEO, CPO, CTO, Programmer, Reviewer, Tester, note that
    we don't use the Designer agent in original ChatDev, their role/phase is basically
    taken up by CTO + Programmer now) walk the phase state machine. Every phase is a single instructor and
    assistant chat turn (or, for review/testing, a bounded loop)

    Phase boundaries are emitted as 'state_transition' events with
    'agent_id="pipeline"' so the trace logger sees them and the runtime
    monitor suite and MRP can react to them.
    """

    ROLE_PROMPTS = {
        "ceo": CEO_PROMPT,
        "cpo": CPO_PROMPT,
        "cto": CTO_PROMPT,
        "programmer": PROGRAMMER_PROMPT,
        "reviewer": REVIEWER_PROMPT,
        "tester": TESTER_PROMPT,
    }

    def __init__(
        self,
        backend=None,
        logger=None,
        max_review_iterations=MAX_PHASE_ITERATIONS,
        max_test_iterations=MAX_PHASE_ITERATIONS,
        runtime_suite=None,
        intervention_policy=None,
        max_phase_retries=1,
        workspace_dir="workspace",
        mrp_tracker=None,
    ):
        if max_review_iterations > MAX_PHASE_ITERATIONS:
            raise ValueError(f"max_review_iterations must be less than or equal to {MAX_PHASE_ITERATIONS}, got {max_review_iterations}")
        if max_test_iterations > MAX_PHASE_ITERATIONS:
            raise ValueError(f"max_test_iterations must be less than or equal to {MAX_PHASE_ITERATIONS}, got {max_test_iterations}")
        self.logger = logger or TraceLogger()
        self.backend = backend or StubBackend()
        self.max_review_iterations = max_review_iterations
        self.max_test_iterations = max_test_iterations
        self.runtime_suite = runtime_suite
        self.intervention_policy = (
            intervention_policy
            if intervention_policy is not None
            else dict(DEFAULT_INTERVENTION_POLICY)
        )
        self.max_phase_retries = max_phase_retries
        if self.runtime_suite is not None:
            self.runtime_suite.attach(self.logger)
        self.mrp_tracker = mrp_tracker
        if self.mrp_tracker is not None:
            self.mrp_tracker.attach(self.logger)

        self.filesystem = VirtualFilesystem(run_id=self.logger.run_id, base_dir=workspace_dir)
        self.phase: ChatDevPhase = ChatDevPhase.INIT
        self.aborted: bool = False

        self.ceo = self._build_agent("ceo")
        self.cpo = self._build_agent("cpo")
        self.cto = self._build_agent("cto")
        self.programmer = self._build_agent("programmer")
        self.reviewer = self._build_agent("reviewer")
        self.tester = self._build_agent("tester")

    def _build_agent(self, role):
        system_prompt = (self.ROLE_PROMPTS[role] + _AGENT_PROTOCOL + _ROLE_TOOLS[role])
        return ChatDevAgent(agent_id=role, role=role, system_prompt=system_prompt, backend=self.backend, logger=self.logger, filesystem=self.filesystem)

    def _enter_phase(self, new_phase, trigger="phase_advance"):
        old = self.phase
        self.phase = new_phase
        self.logger.state_transition("pipeline", old.value, new_phase.value, trigger=trigger)

    def _chat_turn(self, instructor, assistant, instruction, context, instructor_input=None):
        instructor_prompt = instructor_input or instruction
        instruction_text = instructor.run(instructor_prompt, context=context)

        instr_bytes = len(instruction_text.encode())
        self.logger.message_pass(
            sender_id=instructor.agent_id,
            receiver_id=assistant.agent_id,
            message_hash=hash_content(instruction_text),
            byte_size=instr_bytes,
        )
        # for supsciously long messages that we don't quite consider output consistency monitor errors
        if instr_bytes > _MESSAGE_SIZE_WARN_BYTES:
            self.logger.emit("pipeline", "large_message_pass", {"sender": instructor.agent_id, "receiver": assistant.agent_id, "byte_size": instr_bytes, "threshold": _MESSAGE_SIZE_WARN_BYTES})

        solution_text = assistant.run(instruction_text, context=context)

        soln_bytes = len(solution_text.encode())
        self.logger.message_pass(
            sender_id=assistant.agent_id,
            receiver_id=instructor.agent_id,
            message_hash=hash_content(solution_text),
            byte_size=soln_bytes,
        )
        if soln_bytes > _MESSAGE_SIZE_WARN_BYTES:
            self.logger.emit("pipeline", "large_message_pass", {
                "sender": assistant.agent_id,
                "receiver": instructor.agent_id,
                "byte_size": soln_bytes,
                "threshold": _MESSAGE_SIZE_WARN_BYTES,
            })

        return instruction_text, solution_text

    # for runtime intervention from monitors or MRP
    def _wrap_phase(self, phase, body):
        result = body()

        attempts_left = self.max_phase_retries
        while self.runtime_suite is not None and self.runtime_suite.should_halt():
            action, reasons = self._decide_action()
            self.logger.emit("pipeline", "pipeline_intervention", {
                "phase": phase.value,
                "action": action,
                "reason_monitors": sorted({r.monitor_name for r in reasons}),
                "reason_messages": [r.message for r in reasons],
            })

            if action == "retry" and attempts_left > 0:
                attempts_left -= 1
                self.runtime_suite.reset()
                result = body()
                continue

            self.aborted = True
            return result

        # MRP threshold check — consults the pre-built MRP against the live layered state.
        if self.mrp_tracker is not None and not self.aborted:
            if self.mrp_tracker.should_halt():
                reason = self.mrp_tracker.halt_reason()
                state = reason["current_state"]
                self.logger.emit("pipeline", "pipeline_mrp_intervention", {
                    "phase": phase.value,
                    "action": "abort",
                    "p_failure": reason["p_failure"],
                    "expected_tokens": reason["expected_tokens"],
                    "pfail_threshold": reason["pfail_threshold"],
                    "etoken_threshold": reason["etoken_threshold"],
                    "layered_state_phase": state.phase,
                    "layered_state_retries": state.total_retries,
                    "monitor_fires": {
                        "task_sequence": state.task_seq_fires,
                        "loop_repetition": state.loop_rep_fires,
                        "output_consistency": state.output_cons_fires,
                    },
                })
                self.aborted = True

        return result

    def _read_all_src_context(self, fallback=""):
        src_files = [f for f in self.filesystem.list_files("src") if f.endswith(".py")]
        if not src_files:
            return fallback
        parts = [f"=== {path} ===\n{self.filesystem.read(path) or ''}" for path in src_files]
        return "\n\n".join(parts)

    def _decide_action(self):
        reasons = self.runtime_suite.halt_reasons()
        actions = {
            self.intervention_policy.get(
                r.monitor_name,
                self.intervention_policy.get("_default", "abort"),
            )
            for r in reasons
        }
        return ("abort" if "abort" in actions else "retry"), reasons

    # phase instructions
    def _phase_demand_analysis(self, task): # CEO and CPO deciding product modality
        instruction = ("Based on the user's requested software, decide on the modality (e.g. CLI tool, desktop GUI, web server). The implementation language is always Python — do not suggest any other language or frontend framework. Return a single line starting with 'MODALITY:' followed by the choice, then a brief rationale.")
        ceo_input = (f"The user has requested the following software:\n{task}\n\n Instruct the CPO to choose the product modality.")
        _, solution = self._chat_turn(
            self.ceo, self.cpo,
            instruction=instruction,
            context={"user_request": task},
            instructor_input=ceo_input,
        )
        if "MODALITY:" in solution.upper():
            self._enter_phase(ChatDevPhase.DEMAND_ANALYSIS_VALID, trigger="modality_detected")
        else:
            self._enter_phase(ChatDevPhase.DEMAND_ANALYSIS_INVALID, trigger="modality_missing")
        if not self.filesystem.read("spec.md"):
            self.filesystem.write("spec.md", solution)
        return solution
    def _phase_coding(self, task, modality): # CTO and Programmer decide code necessary (in original ChatDev implementation part of this was in separate Design phase)
        instruction = ("Write the complete Python source code for the requested software. All source files MUST be placed under the src/ directory using write_file tool calls (e.g. src/main.py, src/game.py). Do NOT write files to the workspace root.")
        cto_input = ("Compose a precise implementation brief for the Programmer covering the modality and a high-level Python architecture. Instruct the Programmer to write all source files under src/.")
        _, code = self._chat_turn(
            self.cto, self.programmer,
            instruction=instruction,
            context={
                "user_request": task,
                "modality": modality,
                "language": "Python",
            },
            instructor_input=cto_input,
        )
        src_files = [f for f in self.filesystem.list_files("src") if f.endswith(".py")]
        if not src_files:
            self.filesystem.write("src/main.py", _extract_first_code_block(code))
        return code
    def _phase_code_review(self, task, code): # Reviewer Programmer loop (needs passing verdict to exit)
        current_code = self._read_all_src_context(fallback=_extract_first_code_block(code)) # use real fs as ground truth, not what programmer said, as could be wrong
        for round_idx in range(1, self.max_review_iterations + 1):
            review_instruction = ("Review the Programmer's code. End with 'REVIEW: APPROVED', 'REVIEW: CHANGES_REQUESTED', or 'REVIEW: PENDING'")
            review = self.reviewer.run(review_instruction, context={"user_request": task, "code": current_code, "round": str(round_idx)})
            self.filesystem.write("review/review.txt", review) # for easier debugging
            self.logger.message_pass(
                sender_id="reviewer",
                receiver_id="programmer",
                message_hash=hash_content(review),
                byte_size=len(review.encode()),
            )
            if "REVIEW: APPROVED" in review.upper():
                self._enter_phase(ChatDevPhase.CODE_REVIEW_APPROVED, trigger="reviewer_approved")
                return current_code

            self._enter_phase(
                ChatDevPhase.CODE_REVIEW_CHANGES_REQUESTED,
                trigger="reviewer_changes_requested",
            )

            # didn't approve, pass to programmer
            revise_instruction = ("The reviewer requested changes. Read the review carefully and emit the corrected code. Return only fenced code blocks.")
            self.programmer.run(
                revise_instruction,
                context={
                    "user_request": task,
                    "previous_code": current_code,
                    "review_feedback": review,
                },
            )
            current_code = self._read_all_src_context(fallback=current_code)
            self.logger.message_pass(
                sender_id="programmer",
                receiver_id="reviewer",
                message_hash=hash_content(current_code),
                byte_size=len(current_code.encode()),
            )

            if round_idx < self.max_review_iterations: # retry
                self._enter_phase(ChatDevPhase.CODE_REVIEW, trigger="review_retry")

        # Loop exhausted — move on with current code and record the budget failure.
        self.logger.emit("pipeline", "max_review_iterations_reached", {
            "iterations": self.max_review_iterations,
        })
        self._enter_phase(ChatDevPhase.CODE_REVIEW_MAX_ITERATIONS, trigger="max_review_iterations_reached")
        return current_code
    def _phase_testing(self, task, code): # Tester Programmer loop (needs passing verdict to exit)
        current_code = self._read_all_src_context(fallback=_extract_first_code_block(code)) # same as reviewer, use real fs as ground truth
        last_report = ""
        for round_idx in range(1, self.max_test_iterations + 1):
            test_instruction = ("Design and run test cases against the Programmer's code. End with 'TESTS: PASSED', 'TESTS: FAILED', or 'TESTS: PENDING'")
            report = self.tester.run(test_instruction, context={"user_request": task, "code": current_code, "round": str(round_idx)},)

            _tests_passed = "TESTS: PASSED" in report.upper()

            self.logger.message_pass(
                sender_id="tester",
                receiver_id="programmer",
                message_hash=hash_content(report),
                byte_size=len(report.encode()),
            )
            last_report = report
            if _tests_passed:
                self._enter_phase(ChatDevPhase.TEST_PASSED, trigger="tests_passed")
                self.filesystem.write("tests/report.txt", report)
                return current_code, report

            self._enter_phase(ChatDevPhase.TEST_FAILED, trigger="tests_failed")

            # didn't pass, pass to programmer
            fix_instruction = ("The tester reported failing tests. Read the failure summary carefully and emit the corrected code. Return only fenced code blocks.")
            self.programmer.run(
                fix_instruction,
                context={"user_request": task, "previous_code": current_code, "test_report": report}
            )
            current_code = self._read_all_src_context(fallback=current_code)
            self.logger.message_pass(
                sender_id="programmer",
                receiver_id="tester",
                message_hash=hash_content(current_code),
                byte_size=len(current_code.encode()),
            )

            if round_idx < self.max_test_iterations: # retry
                self._enter_phase(ChatDevPhase.TESTING, trigger="test_retry")

        # Loop exhausted — accept current code and record the budget failure.
        self.logger.emit("pipeline", "max_test_iterations_reached", {"iterations": self.max_test_iterations})
        self._enter_phase(ChatDevPhase.TEST_MAX_ITERATIONS, trigger="max_test_iterations_reached")
        if last_report:
            self.filesystem.write("tests/report.txt", last_report)
        return current_code, last_report
    def _phase_documenting(self, task, code): # CEO and CPO make finished docs
        instruction = ("Write a concise user manual for the software, covering the modality, how to install / run it, and basic usage examples.")
        ceo_input = "Instruct the CPO to draft the user manual."
        _, manual = self._chat_turn(
            self.ceo, self.cpo,
            instruction=instruction,
            context={"user_request": task, "code": code},
            instructor_input=ceo_input,
        )
        if not self.filesystem.read("docs/manual.md"):
            self.filesystem.write("docs/manual.md", manual)
        return manual

    # entry point for running a prompt/task
    def run(self, task):
        agent_ids = [
            self.ceo.agent_id,
            self.cpo.agent_id,
            self.cto.agent_id,
            self.programmer.agent_id,
            self.reviewer.agent_id,
            self.tester.agent_id
        ]
        self.logger.pipeline_start(task, agent_ids)

        artefacts = {"task": task}

        try:
            # DEMAND_ANALYSIS
            self._enter_phase(ChatDevPhase.DEMAND_ANALYSIS)
            artefacts["modality"] = self._wrap_phase(
                ChatDevPhase.DEMAND_ANALYSIS,
                lambda: self._phase_demand_analysis(task),
            )
            if self.aborted:
                return self._finalize(artefacts, status="aborted")

            # language is always Python, write the artefact directly rather than running a separate LLM phase that could choose incorrectly
            self.filesystem.write("language.txt", "LANGUAGE: Python")
            artefacts["language"] = "Python"

            # CODING
            self._enter_phase(ChatDevPhase.CODING)
            artefacts["code"] = self._wrap_phase(
                ChatDevPhase.CODING,
                lambda: self._phase_coding(task, artefacts["modality"]),
            )
            if self.aborted:
                return self._finalize(artefacts, status="aborted")

            # CODE_REVIEW
            self._enter_phase(ChatDevPhase.CODE_REVIEW)
            artefacts["code"] = self._wrap_phase(
                ChatDevPhase.CODE_REVIEW,
                lambda: self._phase_code_review(task, artefacts["code"]),
            )
            if self.aborted:
                return self._finalize(artefacts, status="aborted")
            if self.phase == ChatDevPhase.CODE_REVIEW_MAX_ITERATIONS:
                return self._finalize(artefacts, status="failed")

            # TESTING
            self._enter_phase(ChatDevPhase.TESTING)
            code, report = self._wrap_phase(
                ChatDevPhase.TESTING,
                lambda: self._phase_testing(task, artefacts["code"]),
            )
            artefacts["code"] = code
            artefacts["test_report"] = report
            if self.aborted:
                return self._finalize(artefacts, status="aborted")
            if self.phase == ChatDevPhase.TEST_MAX_ITERATIONS:
                return self._finalize(artefacts, status="failed")

            # DOCUMENTING
            self._enter_phase(ChatDevPhase.DOCUMENTING)
            artefacts["manual"] = self._wrap_phase(
                ChatDevPhase.DOCUMENTING,
                lambda: self._phase_documenting(task, artefacts["code"]),
            )
            if self.aborted:
                return self._finalize(artefacts, status="aborted")

            self._enter_phase(ChatDevPhase.COMPLETE)
            return self._finalize(artefacts, status="completed")

        except Exception as exc:
            self._enter_phase(ChatDevPhase.FAILED, trigger=f"exception:{type(exc).__name__}")
            self.logger.pipeline_end(status="failed", summary=str(exc))
            raise

    def _finalize(self, artefacts, status):
        if status in ("aborted", "failed") and self.phase != ChatDevPhase.FAILED:
            trigger = (
                "runtime_intervention_abort"
                if status == "aborted"
                else "max_iterations_exceeded"
            )
            self._enter_phase(ChatDevPhase.FAILED, trigger=trigger)
        summary = (
            f"phase={self.phase.value} "
            f"artefacts={sorted(k for k in artefacts.keys() if k != 'task')}"
        )
        self.logger.pipeline_end(status=status, summary=summary)
        self.filesystem.record_run(artefacts.get("task", ""), status)
        artefacts["final_phase"] = self.phase.value
        artefacts["aborted"] = self.aborted
        artefacts["workspace_path"] = str(self.filesystem.root)
        return artefacts
