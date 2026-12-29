# SOP 11 — Mandatory Human Escalation Matrix
section: escalation

## ESC-1.1  High-value or capped-out disputes
Escalate immediately whenever order_value_inr > ₹2,500, proposed compensation exceeds ₹500, or the customer rejects the maximum policy-allowed wallet credit.
max_credit_inr: 0

## ESC-1.2  Safety, legal, or abusive language
Escalate all cases involving food poisoning, foreign objects, rider misconduct, legal threats, or severe verbal abuse to a trained human specialist without autonomous credit issuance.
max_credit_inr: 0

## ESC-1.3  Uncertain intent or missing order telemetry
If order telemetry is incomplete, policy retrieval returns no clause above confidence threshold, or the LLM fails validation twice, fall back to deterministic rules or escalate to human CX Ops.
max_credit_inr: 0

## ESC-1.4  Repeat escalation on same order
If a customer re-opens support chat on an order that already received an automated credit or notification, route directly to a human agent with the prior trace attached.
max_credit_inr: 0
