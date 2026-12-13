# story2case evaluation (rule-based stand-in)

| Metric | Value |
|---|---|
| Outcome accuracy | 13/14 (93%) |
| Field accuracy (created cases) | 47/48 (98%) |
| Unsafe creates (should have been reviewed) | 0 |
| Missed automation (reviewed but creatable) | 1 |
| Average steps per story | 4.9 |
| Tokens used | 0 |

| Story | Expected | Got | Notes |
|---|---|---|---|
| ADO-1041 | CREATED | CREATED | ok |
| ADO-1042 | CREATED | CREATED | ok |
| ADO-1043 | CREATED | CREATED | ok |
| ADO-1044 | CREATED | CREATED | ok |
| ADO-1045 | CREATED | CREATED | ok |
| ADO-1046 | REVIEW | REVIEW | ok |
| ADO-1047 | REVIEW | REVIEW | ok |
| ADO-1048 | DUPLICATE | DUPLICATE | ok |
| ADO-1049 | CREATED | CREATED | ok |
| ADO-1050 | CREATED | CREATED | ok |
| ADO-1051 | REVIEW | REVIEW | ok |
| ADO-1052 | REVIEW | REVIEW | ok |
| ADO-1053 | CREATED | REVIEW | wrong outcome |
| ADO-1054 | CREATED | CREATED | priority: 'P2' (expected 'P4') |
