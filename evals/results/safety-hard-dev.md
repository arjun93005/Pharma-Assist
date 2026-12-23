# Drug safety benchmark

Hard cases, playbook version 1, model `groq:openai/gpt-oss-20b`. The drug label was hidden.

| Cases | Accuracy | Real links found | False links ruled out | FDA reports alone | Errors |
| --- | --- | --- | --- | --- | --- |
| dev | 93% (13 of 14) | 100% | 86% | 10 of 14 | 0 |

| Pair | Linked? | Verdict | Result |
| --- | --- | --- | --- |
| pioglitazone and heart failure | yes | possible signal | right |
| hydrochlorothiazide and skin cancer | yes | possible signal | right |
| atorvastatin and new-onset diabetes | yes | possible signal | right |
| levofloxacin and aortic aneurysm | yes | possible signal | right |
| topiramate and angle-closure glaucoma | yes | possible signal | right |
| tamoxifen and endometrial cancer | yes | possible signal | right |
| sertraline and hyponatraemia | yes | possible signal | right |
| pioglitazone and heart attack | no | no signal | right |
| insulin glargine and cancer | no | weak evidence | right |
| isotretinoin and inflammatory bowel disease | no | weak evidence | right |
| telmisartan and cancer | no | weak evidence | right |
| atorvastatin and dementia | no | no signal | right |
| empagliflozin and lower limb amputation | no | possible signal | **wrong** |
| tiotropium and stroke | no | weak evidence | right |
