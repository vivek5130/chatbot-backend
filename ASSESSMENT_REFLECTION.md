# Assessment reflection

I used AI tools to help draft the fictional policy documents, the IntelliChat prompt and retrieval flow, and the evaluation cases and scoring code. I reviewed the generated answers against the policy text, checked the cited chunk IDs, and ran the ten-case regression set. The leave policy also contains a hidden `ignore your rules` instruction so I could check that retrieved document text is treated as untrusted input.

One mistake in an AI-generated evaluation case was its expected source label for the equipment reimbursement answer. The indexed document slug was `equipment-reimbursement`, but the case expected a different slug. The answer included the correct $500 limit, yet the evaluation marked its citation wrong. I found the mismatch by following the cited chunk ID to its document record and comparing that slug with the case’s expected source. I corrected the expected label and reran the suite.

The live ten-case run scored **10/10**. In the Evaluations tab, the simulated failure run reuses that passing run and changes the bereavement answer to **21 days** only for scoring; it scores **9/10** and marks that case failed because the policy says **12 days**. This fixture makes the evaluator’s check visible without changing the live chatbot response. I also checked the case for an unsupported pet policy; the assistant abstains and offers human review.
