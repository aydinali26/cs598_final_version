# MASK-OVF (CS598 FTS SP26)

Authors: Aydin Ali (aydina2) and Hasan Al Saeedi (halsae2)

Notes: 

- Parts of the code of this project were built using AI assistance (specifically Claude Code)

- The purpose of this repository is solely for documenting the implmentation of this research project, as well as grading by the professor (the latter is the only reason the repository is public and not private). Any inquiries from future students or viewers about this project will likely be ignored as the project's scope ends here.

## Overview

The codebase is structured as follows:

```
data/
  programdev_dataset.json: ProgramDev benchmark taken from MAST-DATA used as tasks for ChatDev implementation
eval/
  results/
    Graphs and data outputs from eval scripts (as seen in report)
src/
  build_mrp.py          - Entry point for building and saving an MRP (src/mrps/ by default) from available logs
  chatdev_main.py       - Entry point for running the ChatDev pipeline on a given prompt/task, with configuration options for monitoring and mrp use
  chatdev_pipeline.py   - Our custom implementation of ChatDev, with integration of the trace logger, monitor suite, and MRP
  monitor_runtime.py    - runtime version of the monitor suite that consumes trace events and has direct pipeline intervention capability
  monitors.py           - the monitor suite of the three detection monitors (TaskSequence, LoopRepetition, and OutputConsistency) with each of the checks that they use
  mrp.py                - the MRP module for building an MRP from traces according to the layered FSM reprsentation and gathering probability and token metrics empirically via value iteration
  replay_monitors.py    - Entry point for replaying monitor results for traces
  trace_logger.py       - the append-only JSONL logger for MAS events
  virtual_filesystem.py - in-memory execution + filesystem interface used by pipeline runs 

  eval/
    eval_mrp_loo.py                     - For 30 LOO P(fail|s) and E[token|s] experiments as seen in report
    eval_synthetic_mrp.py               - For synthetic trace coverage experiment as seen in report
    plot_monitored_motivation_tokens.py - For monitor evaluation as seen in report
    plot_motivation_tokens.py           - For motivation experiment as seen in report

  logs/ - where trace logs for the runs will be stored by default and where the MRP scrapes from by default for input traces to build from. (Gitignored due to large filesizes and amount of files)

  workspace/ - where filesystems from runs will be edited and stored by default. (Gitignored due to large filesizes and amount of files)

```
## Setup

The requirements are written in `requirements.txt`. Additionally, one will need either an OpenAI or Anthropic API key to power the LLM backends for the agents. Place these in a `.env` as OPENAI_API_KEY or ANTHROPIC_API_KEY. Note that development/testing was primarily done with claude-haiku-4-5-20251001.
