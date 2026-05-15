import json
import subprocess
import time
from pathlib import Path
from typing import Any

class VirtualFilesystem:
    def __init__(self, run_id, base_dir="workspace"):
        self.run_id = run_id
        base = Path(base_dir)
        self.root = base / f"run_{run_id}"
        self.root.mkdir(parents=True, exist_ok=True)
        for subdir in ("src", "tests", "docs"):
            (self.root / subdir).mkdir(exist_ok=True)
        self._index_path = base / "index.json" # path used for keeping track of previous run folders
        self._resolved_root = self.root.resolve()

    def _safe_path(self, path): # makes sure agents can only interact w files in their subdir
        target = (self.root / path).resolve()
        if str(target).startswith(str(self._resolved_root)):
            return target
        return None

    def read(self, path):
        target = self._safe_path(path)
        if target and target.is_file():
            return target.read_text(encoding="utf-8", errors="replace")
        return None
    def write(self, path, content):
        target = self._safe_path(path)
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    def list_files(self, subdir=""):
        base = (self.root / subdir) if subdir else self.root
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file())

    def shell_exec(self, cmd, timeout=30):
        try:
            # runs as subprocess in user environment (so user needs all deps agents will use)
            result = subprocess.run(cmd, shell=True, cwd=str(self.root), capture_output=True, text=True, timeout=timeout,)
            return {"stdout": result.stdout, "stderr": result.stderr, "returncode": result.returncode}
        except subprocess.TimeoutExpired:
            return {"stdout": "", "stderr": f"Command timed out after {timeout}s", "returncode": -1}
        except Exception as exc:
            return {"stdout": "", "stderr": str(exc), "returncode": -1}

    def record_run(self, task: str, status: str) -> None:
        entries = []
        if self._index_path.exists():
            try:
                entries = json.loads(self._index_path.read_text())
            except (json.JSONDecodeError, OSError):
                entries = []
        entries.append({
            "run_id": self.run_id,
            "task": task,
            "status": status,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "workspace": str(self.root),
        })
        self._index_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
