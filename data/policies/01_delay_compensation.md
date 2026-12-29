# SOP 01 — Delivery Delay Compensation
section: delay

## CX-REF-2.1  Minor delay acknowledgement (10–15 min)
If an order is delivered between 10 and 15 minutes after the promised ETA, the system should issue a proactive apology update with a revised ETA. No wallet credit is issued for delays under 15 minutes unless the order also arrives cold or damaged.
max_credit_inr: 0

## CX-REF-2.2  Proactive delay alert before promised ETA
When live predicted SLA breach probability reaches 0.60 or above and predicted delay exceeds 15 minutes while the order is still in transit, OrderPulse may proactively notify the customer with the revised ETA and issue a small goodwill credit of up to ₹40 to prevent support escalation.
max_credit_inr: 40

## CX-REF-2.3  Delay compensation
If an order is delivered more than 15 minutes after the promised ETA due to reasons not caused by the customer, the customer is eligible for a Zomato credit of up to 20% of the order value, capped at ₹150 per order.
max_credit_inr: 150

## CX-REF-2.4  Severe delay compensation (35+ min)
If an order is delivered more than 35 minutes after the promised ETA and the customer reports the delay within 2 hours of delivery, the customer is eligible for a Zomato credit of up to 35% of the order value, capped at ₹200 for non-Gold customers.
max_credit_inr: 200
