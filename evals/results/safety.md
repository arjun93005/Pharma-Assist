# Drug safety benchmark

Standard cases, playbook version 1, model `groq:openai/gpt-oss-20b`. The drug label was hidden.

| Cases | Accuracy | Real links found | False links ruled out | FDA reports alone | Errors |
| --- | --- | --- | --- | --- | --- |
| dev | 100% (12 of 12) | 100% | 100% | 11 of 12 | 0 |
| holdout | 100% (12 of 12) | 100% | 100% | 10 of 12 | 0 |

| Pair | Linked? | Verdict | Result |
| --- | --- | --- | --- |
| metformin and lactic acidosis | yes | possible signal | right |
| atorvastatin and rhabdomyolysis | yes | possible signal | right |
| lisinopril and angioedema | yes | possible signal | right |
| ciprofloxacin and tendon rupture | yes | possible signal | right |
| clozapine and agranulocytosis | yes | possible signal | right |
| ibuprofen and gastrointestinal bleeding | yes | possible signal | right |
| loratadine and tendon rupture | no | no signal | right |
| levothyroxine and agranulocytosis | no | no signal | right |
| metformin and pulmonary fibrosis | no | no signal | right |
| amoxicillin and osteonecrosis of the jaw | no | weak evidence | right |
| lisinopril and tardive dyskinesia | no | no signal | right |
| atorvastatin and osteonecrosis of the jaw | no | no signal | right |
| amiodarone and pulmonary fibrosis | yes | possible signal | right |
| lamotrigine and Stevens-Johnson syndrome | yes | possible signal | right |
| valproic acid and pancreatitis | yes | possible signal | right |
| canagliflozin and diabetic ketoacidosis | yes | possible signal | right |
| alendronate and osteonecrosis of the jaw | yes | possible signal | right |
| haloperidol and tardive dyskinesia | yes | possible signal | right |
| loratadine and agranulocytosis | no | no signal | right |
| levothyroxine and tendon rupture | no | no signal | right |
| cetirizine and pulmonary fibrosis | no | weak evidence | right |
| amlodipine and osteonecrosis of the jaw | no | no signal | right |
| montelukast and lactic acidosis | no | weak evidence | right |
| finasteride and rhabdomyolysis | no | no signal | right |
