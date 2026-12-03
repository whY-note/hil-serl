# Actor background communication and bounded velocity continuation

User authorization: align with VOCAE by moving experience uploads/statistics off
control and permitting finite action continuation. No feature switch or CLI flag.

## Design
- One communications thread constructs, validates, uses and closes its TrainerClient.
  The model subscription remains its existing independent thread. Startup validation
  must complete before any environment reset/control.
- Main thread inserts immutable transitions into guarded upload stores, requests
  coalesced uploads, and queues episode statistics. Periodic actor statistics retain
  only their newest pending value. All network requests run on the owner thread.
- Upload stores snapshot latest ID and pending rows under one lock. Server ACKs
  advance acknowledgment only on success. A full unacknowledged queue fails visibly
  rather than overwriting data. Temporary network timeouts retry off the control loop.
- Preserve replay files and actual action/intervention semantics. On shutdown pause
  environment before persistence/network drain; bounded drain reports failure and
  leaves replay on disk. Background exceptions surface before the next action.
- Use the native finite velocity lease for continuation: only franka_hilserl.yaml
  sets command_timeout_s to 0.2 (10 Hz window + 100 ms grace). Never renew a lease
  from a device tick/heartbeat; fresh action replaces it, zero brakes, end/reset/
  close stop, and expiration still brakes. Other robot profiles keep their settings.

## Execution and acceptance
1. Write failing tests for blocked uploads/stats while actor advances, network
   thread/socket ownership, final draining/error handling and coherent snapshots.
2. Implement a focused background communications module, guarded upload stores,
   integrate run_actor, and fix Agentlace ACK handling for the snapshot path.
3. Test finite continuation with the fake Franka SDK: motion past 150 ms, braking
   by 200 ms, no self renewal, zero/pause overrides; update config regression.
4. Regress policy/manual transitions, F/reset, replay, generic Gym, loopback network
   and shutdown. Run lint, syntax, and narrow diff review. No real hardware runs.

Periodic replay disk flush remains the existing bounded-period behavior; network
latency no longer enters control. This does not promise hard real-time scheduling.
