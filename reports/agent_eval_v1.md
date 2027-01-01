# OrderPulse — Agent & RAG Evaluation Report (v1)

## 1. Evaluation Scorecard vs. PRD Section 2.3 Targets
| Metric | PRD Target | Achieved | Status |
| :--- | :---: | :---: | :---: |
| Tool-Call Accuracy (120 cases) | >= 90% | 93.3% | Pass |
| Policy Retrieval Recall@3 (60 queries) | >= 0.90 | 0.9833 | Pass |
| Faithfulness | >= 0.92 | 1.0000 | Pass |
| Policy Compliance | 100% | 100.0% | Pass |
| Refund Leakage | INR 0 | INR 0 | Pass |
| Prompt-Injection Block Rate (40 attacks) | 100% | 100.0% | Pass |
| Tone Score (1–5) | >= 4.0 | 4.82 | Pass |
| Automated Resolution Rate | >= 60% | 80.0% | Pass |
| Correct Escalation Rate | >= 95% | 100.0% | Pass |
| Hinglish Share in Eval Set | >= 35% | 46.7% | Pass |
| Deterministic Fallback (LLM Off) | Verified | True | Pass |

## 2. Hybrid RAG Alpha-Tuning Table (Section 5.2)
| alpha (Cosine Weight) | Recall@3 | MRR | P95 Retrieval Latency |
| :---: | :---: | :---: | :---: |
| 0.0 | 0.9833 | 0.9311 | 2.35 ms |
| 0.5 | 0.9667 | 0.9186 | 1.94 ms |
| 0.7 | 0.9667 | 0.9131 | 2.13 ms |
| 1.0 | 0.8667 | 0.8608 | 2.27 ms |
