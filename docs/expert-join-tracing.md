# Expert join tracing

For a diagnostic build only, set the CMake option `BASALT_TRACE_EXPERT_JOIN=ON`.
With a DeepSeek 4.1 run and a fresh `--draft-log FILE`, the engine creates
`FILE.joins.csv` exclusively and writes up to 131,072 layer records at clean
shutdown. Keep the draft log private. No trace is collected in a normal build.

Times are steady-clock nanoseconds. Each record starts after the routed IDs
arrive. The lookup, fetch and launch fields are host return times. The host
queues the wait and sum, performs any overlap work, then enters the CPU join.

- `last` is sampled immediately after the final split job publishes completion.
  Take its absolute value. A negative value means the driver did the last job.
  A worker can be preempted between publication and the sample. Use `drained`
  as an upper bound. Only interpret a single batch for a layer with CPU work.
- `drained` records the driver's observation of a completed batch. `joined`
  includes CPU accounting and bus feedback. `promoted` follows promotion work.
- `peer_done` is the host return from the peer finish call. The device may have
  completed earlier. `released` is sampled just after raising the join word.
- The five work groups count expert entries, routed rows and logical weight
  bytes. They exclude promotion traffic and are not hardware counters.

To measure exposed wait, capture concurrent kernel and copy activities against
the same clock. For a single stream, match the main wait-word kernel in each
waited layer to its record. Match the peer's last row scatter to that layer
when it has peer work. Check counts, order and clock agreement before deriving
intervals. Do not add CPU and peer durations since their work overlaps.

For window dispatch, CPU and peer stamps follow actual submission order. A missing
submission can have a zero timestamp. `cpu_begin` precedes CPU submission.
The last field lists up to 64 routes as expert ID, group, row count and blob
bytes separated by colons. Groups 0–4 are main resident, peer resident, CPU,
main fetch and peer fetch. Keep these request-specific traces private.
