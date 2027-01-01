# OrderPulse — Load Test & Concurrency Benchmark Report

- **Concurrency:** `50` users (`asyncio.Semaphore(50)`), `100` requests per endpoint.
- **Model Backend:** `orderpulse-net-v1` | **LLM Mode:** `deterministic-local`

## Latency Percentiles vs. PRD Section 2.4 Targets
| Endpoint | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (req/s) | PRD P95 Target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `POST /v1/risk/score` | 0.14 | 0.41 | 1.82 | 2321.6 | < 40 ms |
| `POST /v1/agent/resolve` | 2417.9 | 3014.64 | 3020.34 | 18.3 | < 3,500 ms |

## Bottleneck Analysis
- CPU-bound `OrderPulseNet` inference runs inside `asyncio.to_thread` so the FastAPI event loop remains unblocked under 50 concurrent users.
- In the agent graph, `predict_order_risk` and `get_order_timeline` execute concurrently via `asyncio.gather`, while repeated policy lookups hit `@ttl_cache`.
- Under remote LLM providers, network RTT dominates P95 latency; the 2.5 s `asyncio.wait_for` timeout guarantees bounded tail latency via Layer 5 fallback.
