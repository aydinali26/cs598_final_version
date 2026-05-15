from monitors import Verdict, TaskSequenceMonitor, LoopRepetitionMonitor, OutputConsistencyMonitor

_VERDICT_SEVERITY = {
    Verdict.PASS: 0,
    Verdict.INCONCLUSIVE: 0,
    Verdict.WARN: 1, 
    Verdict.FAIL: 2,
}

class RuntimeMonitorSuite:
    def __init__(self, monitors=None, halt_threshold=Verdict.FAIL, on_violation=None):
        self._monitors = list(monitors or [])
        self._halt_threshold = halt_threshold # in case user wants to use runtime but not w complete halting, default is always just fail
        self._on_violation = on_violation
        self._violations = []
        self._logger = None

    def add(self, monitor):
        self._monitors.append(monitor)
        return self

    def default_suite(self):
        self.add(TaskSequenceMonitor())
        self.add(OutputConsistencyMonitor())
        self.add(LoopRepetitionMonitor())
        return self

    def attach(self, logger): # for trace logger callbacks
        self._logger = logger
        logger.add_callback(self._on_event)
        return self
    def detach(self):
        if self._logger is not None:
            self._logger.remove_callback(self._on_event)
            self._logger = None
    def reset(self):
        """Clear monitor state and accumulated violations."""
        for m in self._monitors:
            m.reset()
        self._violations.clear()

    # stream event to each monitor
    def _on_event(self, event):
        for monitor in self._monitors:
            for result in monitor.update(event):
                self._violations.append(result)
                if self._on_violation is not None:
                    try:
                        self._on_violation(result)
                    except Exception as cb_exc:
                        print(f"[runtime_suite] on_violation raised {cb_exc!r}")

    def get_violations(self):
        return list(self._violations)
    def should_halt(self) -> bool:
        return any(_VERDICT_SEVERITY[r.verdict] >= _VERDICT_SEVERITY[self._halt_threshold] for r in self._violations)
    def halt_reasons(self):
        return [r for r in self._violations if _VERDICT_SEVERITY[r.verdict] >= _VERDICT_SEVERITY[self._halt_threshold]]

    # so that we can use "with" for suite and auto detach
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.detach()
