# SOP 09 — Monsoon, Weather & Festival Surge Rules
section: delay

## CX-WTH-1.1  Monsoon and stormy weather grace buffer
During Stormy weather or heavy monsoon alerts, proactive updates should explain rider safety conditions clearly. Delay compensation still applies beyond 20 minutes late, capped at ₹150 standard / ₹250 Gold.
max_credit_inr: 150

## CX-WTH-1.2  Festival surge communication (Diwali, Eid, New Year's Eve)
On festival days (is_festival = True), restaurants experience 2x–3x volume. Proactive notifications should be sent when predicted delay exceeds 15 minutes, setting realistic ETA expectations before applying standard delay caps.
max_credit_inr: 150

## CX-WTH-1.3  IPL match night peak batching
During evening match windows (19:30–23:30), elevated kitchen load and batched deliveries are common. If predicted breach probability exceeds 0.70 while food is still preparing, notify the customer early and trigger a zone ops alert if congestion is severe.
max_credit_inr: 40
