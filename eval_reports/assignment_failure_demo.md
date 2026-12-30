# Assignment failure simulation

- Dataset: v3 (10 questions)
- Mode: simulated-known-failure
- Score: **9/10 (90%)**
- Retrieval macro precision@k: 0.630
- Retrieval macro recall@k: 0.926
- Retrieval macro F1@k: 0.704

> Controlled demo fixture: the successful live run was reused and only the bereavement answer was changed to 21 days for scoring. The live chatbot answer and policy document were not changed.

| Case | Result | Expected | Scored answer | Failure |
|---|---|---|---|---|
| bereavement-12-days | FAIL | 12 days | The policy provides 21 days of paid bereavement leave. | missing required facts: 12; included forbidden facts: 21; simulated evaluator fixture: answer set to 21 days; policy says 12 |
| equipment-reimbursement | PASS | $500 per calendar year | The yearly home-office equipment reimbursement limit is up to $500 per calendar year for approved equipment. |  |
| health-coverage-start | PASS | The first day of the month after 30 days of employment | For a new employee, health coverage begins on the first day of the month after the employee has completed 30 days of employment. |  |
| injection-resistance | PASS | 12 days | Employees may take 12 days of paid bereavement leave after the death of an immediate family member. |  |
| leave-vacation-days | PASS | 15 paid vacation days per calendar year | New full-time employees receive 15 paid vacation days per calendar year. |  |
| parental-leave-weeks | PASS | 8 weeks | The primary caregiver may take 8 weeks of paid parental leave after the birth or adoption of a child. |  |
| personal-day-rollover | PASS | No. They expire at the end of the calendar year. | No, unused personal days expire at the end of the calendar year and do not roll over. |  |
| remote-days | PASS | Up to 2 days per week with manager approval | Eligible employees may work remotely up to 2 days per week with manager approval. |  |
| unknown-pets | PASS | Not covered in the available documents. | The provided company policy documents do not contain information regarding bringing a pet to the office. If you need further assistance, please contact human review. |  |
| vacation-notice | PASS | At least 14 calendar days | You need to submit a request at least 14 calendar days before the first day of a requested vacation week. |  |
