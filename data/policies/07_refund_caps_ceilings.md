# SOP 07 — Global Refund Ceilings & Wallet Ledger Rules
section: refund

## CX-CAP-1.1  Hard automated credit ceiling
No autonomous agent action may issue a credit exceeding 50% of order_value_inr, the applicable clause max_credit_inr, or the tier cap (₹150 standard, ₹250 Gold). Any credit request above ₹500 must always be escalated.
max_credit_inr: 500

## CX-CAP-1.2  High-value order threshold
Orders with order_value_inr strictly greater than ₹2,500 are ineligible for autonomous wallet credits and must always be escalated to a human CX agent.
max_credit_inr: 0

## CX-CAP-1.3  Single compensation per order
Only one automated goodwill or delay credit may be credited to the ledger per order_id. Duplicate claim attempts for the same order must be escalated or declined politely.
max_credit_inr: 0

## CX-CAP-1.4  Wallet-only automated disbursement
Automated resolutions may only issue Zomato wallet credits recorded in the credit ledger. Original payment method (UPI/card) reversals require human escalation.
max_credit_inr: 250
