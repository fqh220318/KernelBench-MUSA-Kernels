# GPU re-verification window (R3-07)

- Date: 2026-11-28
- Maintainer decision (session): an independent GPU window is approved **provided it
  does not interfere with other tasks on the server**.
- Constraints recorded for execution:
  - R3-01..R3-06 must be frozen first;
  - no process of another user is started, stopped or reprioritized;
  - the runner may use only the free MTT S4000 device and must clean up child
    processes/timeouts;
  - before/after each batch, record GPU state, running processes and tree status;
  - if the device is occupied at execution time, stop and request a new window
    instead of competing for resources.
- Evidence to save: window approval (this file), per-batch commands, device/snapshot,
  full stdout/stderr, exit codes, and the new evidence root/tag.
