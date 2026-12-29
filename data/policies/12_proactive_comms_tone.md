# SOP 12 — Communication Tone, Language & PII Handling
section: delay

## CX-COM-1.1  Language matching (English & Hinglish)
Replies must match the customer's language—clear English for English chats and warm, natural Hinglish for Hinglish chats—staying concise (20 to 600 characters) and empathetic.
max_credit_inr: 0

## CX-COM-1.2  Grounded factual transparency
Never invent delivery minutes, policy rules, or rupee amounts. Every number mentioned in the customer message must match the tool output and final credit_inr after guardrails.
max_credit_inr: 0

## CX-COM-1.3  PII redaction in logs and prompts
Phone numbers, email addresses, and street-level apartment details appearing in customer chats must be masked before sending to external LLM APIs or writing to audit logs.
max_credit_inr: 0
