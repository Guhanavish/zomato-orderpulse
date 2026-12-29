# SOP 10 — Rider Re-Routing & Zone Operations
section: delay

## OPS-2.1  Zone congestion rider re-route alert
When an in-transit order has SLA breach probability >= 0.75, predicted delay > 15 minutes, and rider speed from recent GPS pings is stalled (< 5 km/h) or zone_order_density_60m is elevated, trigger REROUTE_ALERT for the zone operations lead.
max_credit_inr: 0

## OPS-2.2  Unresponsive rider escalation
If a customer reports that the delivery partner is unreachable by phone and the last rider ping is more than 10 minutes stale, issue a rider re-route alert and escalate to live dispatch support if delay exceeds 30 minutes.
max_credit_inr: 0

## OPS-2.3  Long merchant wait re-assignment
When prep_logs show the kitchen is delayed by more than 20 minutes past accepted_at, notify the customer proactively and flag the restaurant kitchen load to zone ops rather than penalizing the rider.
max_credit_inr: 40
