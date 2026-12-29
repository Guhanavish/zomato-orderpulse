# SOP 05 — Missing Items
section: refund

## CX-MIS-1.1  Single add-on or side item missing
If a low-value add-on (bread, beverage, dip, dessert) is missing on an order under ₹2,500 and customer has fewer than 3 claims in 30 days, issue wallet credit capped at ₹120 without requiring human review.
max_credit_inr: 120

## CX-MIS-1.2  Main entree missing from order
If the primary dish is missing from a delivered order, verify kitchen prep log notes; issue up to 50% of order value capped at ₹250 as immediate wallet credit, or escalate if the customer insists on re-delivery.
max_credit_inr: 250

## CX-MIS-1.3  Missing item on high-value party order
Missing-item claims on orders above ₹2,500 require human verification with the restaurant merchant before any refund or credit is issued.
max_credit_inr: 0
