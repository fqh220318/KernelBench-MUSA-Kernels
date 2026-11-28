# R4-00 GPU window and raw-log custody

- Date: 2026-11-28
- Maintainer decision (session): an independent GPU window is approved for R4-07,
  provided it does not interfere with other tasks on the server.
- Constraints: R4-01..R4-06 must be CPU-green and frozen first; no other user's process
  may be started, stopped or reprioritized; only the free MTT S4000 device may be used;
  timeouts must clean only this task's children; GPU/process/Git state is recorded
  before and after every batch.
- Custody: per-run `.child.json/.out/.err` and per-batch command/stdout/stderr/exit-code
  files are retained and indexed; empty stderr is preserved as a 0-byte file with a
  SHA-256. Missing or non-mappable logs fail the release validation.
- If the device is occupied at execution time, stop and request a new window instead of
  competing for resources.
