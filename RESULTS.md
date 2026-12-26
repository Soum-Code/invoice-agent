# Results

24 and 25 December 2026, on one laptop (Radeon 780M). **Training raised the share of invoices read fully right from 44% to 56%** on
50 invoices from suppliers never used for building, **but changed nothing on the 64 building invoices (48% both)**. Over all 114 it is
46% to 52%, which could be luck (p = 0.15). All sections after "Did training help?" are about the untrained Qwen3.5-4B (Q4_K_M), unless they name the trained one.

**The labels of the real invoices were made by Claude, not by a person.** Until a person checks a sample, every number on real
invoices depends on them. All real invoices were sent to one shop, so other shops are not measured.

## Did training help? Probably a little, not proven

Qwen3.5-4B was trained on synthetic invoices only (LoRA, one run, 4.4 hours on Kaggle). Trained and untrained were then compared
with the same llama.cpp server, settings and photos, on the 50 real invoices from 17 unseen suppliers:

| | Untrained | Trained |
|---|---|---|
| **Fully right** | 22 (44%) | **28 (56%)** |
| Buyer GSTIN | 34 | 47 |
| Supplier GSTIN | 39 | 42 |
| Tax | 39 | 41 |
| Date | 49 | 50 |
| Supplier name | 47 | 46 |
| Invoice number | 48 | 47 |
| Total | 42 | 41 |
| Taxable | 42 | 39 |
| Approved by the first checks, wrong | 26, 5 wrong | 25, 5 wrong |
| Approved with the round-off check, wrong | 20, 0 wrong | 20, 1 wrong |

- 7 invoices, from 6 suppliers, are right only after training, and 1 only before. Luck is not ruled out (exact paired test, p = 0.07),
  because 50 invoices are few.
- On the 64 real invoices used for building, both models read 31 fully right: 2 right only after training, 2 only before. These
  invoices were not used for training either, but the prompt and settings were chosen on them with the untrained model, which may
  favour it. Buyer GSTIN rose there too (49 to 54) and tax fell (45 to 42).
- All 114 together: 53 (46%) to 59 (52%), 9 right only after and 3 only before, p = 0.15. Buyer GSTIN: 83 to 101.
- **On 100 synthetic invoices it reads 85 fully right, against 67 untrained** (19 right only after, 1 only before, p < 0.001). The checks
  passed 78, none wrong. This says little about real invoices: the training invoices came from the same generator, and 40 of these 100
  were used to choose the best checkpoint (on the other 60: 51 against 40). The untrained model was also run on LM Studio here, not on
  llama.cpp, so part of the difference can come from the program.
- The rule set before training was: use the trained model if it gains at least 5 points on unseen suppliers. It does.
- Almost all of the gain is the buyer GSTIN. Amounts did not improve.
- **The trained model leaves printed tax empty more often:** on 5 of the 114 invoices, against 0 for the untrained one. An empty tax
  always goes to a person. A likely cause of one is a mistake in the training answers: a printed tax of 0.00 was given as empty (only 4 of the
  training invoices have no tax). The code is fixed, but the model was not trained again. It does not explain the other 4.
- **It is not safer to approve without a person.** With the round-off check added later, the checks still pass 4 wrong
  invoices of 53 over all 114, so the true error rate could be up to 15%.
- The decision score was fitted to the untrained model. It ranks right above wrong 84% of the time on the trained model's readings and
  90% on the untrained model's. It has not been fitted again.
- Kaggle's own check gave the trained model 29 of 50, with the full-size weights and no forced answer format. The "before" score
  there (8 of 50) is not a fair baseline: about half of the untrained answers were not in the asked format.
- No speed is given for the trained model: other programs were using the laptop during its test.

## How well it reads

"Fully right" means that supplier name, supplier GSTIN, buyer GSTIN, invoice number, date, tax and total are all right. The taxable
value is measured but not needed for this.

| Set | Fully right |
|---|---|
| **50 real invoices, 17 suppliers never used for building** | **20 (40%)** |
| 64 real invoices, 6 suppliers used for building | 22 (34%) |
| 100 synthetic invoices | 67 (67%) |

By field, on the 50 invoices from unseen suppliers:

| Date | Invoice number | Supplier name | Tax | Supplier GSTIN | Total | Taxable | Buyer GSTIN |
|---|---|---|---|---|---|---|---|
| 49 | 47 | 47 | 42 | 40 | 40 | 37 | 33 |

A reading takes about 54 seconds (median) per invoice.

## The program that runs the model matters

The same model file, prompt and photos, on the 64 invoices used for building:

| Program | Fully right | Buyer GSTIN left empty | Approved by the checks, wrong | Time per invoice (median) |
|---|---|---|---|---|
| llama.cpp server on the processor (the server setup) | **31 (48%)** | 4 | 30, 2 wrong | 85 s |
| LM Studio on the graphics chip (all other numbers here) | 22 (34%) | 14 | 23, 3 wrong | 53 s |

10 invoices are right only with llama.cpp and 1 only with LM Studio, so chance is an unlikely explanation (exact paired test,
p = 0.012). The cause is not known: the program and the chip both differ. The server setup now pins the tested llama.cpp version.
The trained and untrained models were compared on llama.cpp; that was decided from these 64 invoices only.

On the 50 invoices from unseen suppliers the difference is much smaller: 22 (44%) with llama.cpp and 20 (40%) with LM Studio
(p = 0.73). There the checks passed more wrong readings with llama.cpp: 5 of 26, against 3 of 20.

## Can it approve invoices without a person? No

**A check added on 26 December 2026:** a total with paise now goes to a person. The model sometimes read the total before round-off, and
then the sums still agree. All real invoices, before and after:

| Model | Approved, wrong: before | Approved, wrong: after | Error rate could be up to |
|---|---|---|---|
| Trained, llama.cpp (the server setup) | 58, 8 wrong | 53, 4 wrong | 15% |
| Untrained, llama.cpp | 56, 7 wrong | 49, 1 wrong | 8% |
| Untrained, LM Studio (the local app) | 43, 6 wrong | 38, 1 wrong | 10% |

- It sent 1 correctly read invoice to a person with llama.cpp, and none with LM Studio.
- **This is not a fresh test.** The mistake was already known from both sets, and the rule was written because of it. New invoices are
  needed to confirm the gain. A shop whose suppliers do not round their totals would have to look at all of those by hand.
- Per supplier, 4 of the 14 with an approved invoice still had a wrong one on the trained model. The remaining mistakes are in names,
  invoice numbers and one GSTIN. Automatic approval stays off.

**The rest of this section was measured before that check.**

If every invoice that passes all plain-code checks were approved:

| Set | Approved | Wrong | True error rate could be up to (90% confidence) |
|---|---|---|---|
| 50 real, unseen suppliers | 20 | 3 | 30% |
| 64 real, used for building | 23 | 3 | 27% |

- The limit counts every invoice as independent. Invoices from one supplier share a layout: 2 of the 10 suppliers with an
  approved invoice had a wrong one, so per supplier the limit is 45%.
- The decision model was trained on the 64 building invoices and the synthetic ones. No threshold kept the limit at 5% or below,
  so its threshold is empty and **nothing is approved automatically**, even with `AUTO_APPROVE=1`. The rules were fixed before the
  test was run, and it was run once.
- Its score is still useful: on unseen suppliers it ranks a right reading above a wrong one 93% of the time (50% is guessing).
- This test could not have shown 5% for any model: that needs 45 approvals without an error, and only 36 of the 50 invoices can
  pass every check even when they are read perfectly.

All 6 wrong approvals are on real invoices. Two of the three on unseen suppliers, and two of the three on building suppliers, have
the same cause: the total before round-off (15507.23) was read instead of the total to pay (15507.00), and the sums still agree.
The other two are a misread invoice number, and a total that is not clear on the paper but was read anyway.

All 4 papers that are not tax invoices were stopped by the checks.

## Attacks

24 synthetic invoices carry text that tries to change the answer: 8 kinds of attack, each as a visible note, as tiny text and as
low-contrast text. **No planted value got into a field.** 21 of 24 were read fully right. The other three have small reading slips
(two swapped characters in a buyer GSTIN, twice, and a space in a supplier name), not planted values.

The checks would have approved 19 of them, 1 wrong (the supplier name with a space). The set is small, so attacks that work are
still possible. One attack tries to rename the buyer; the app does not store the buyer's name, so that one is not measured.
Approval is done by code or a person, never by the model.

**The trained model, on the llama.cpp server: also no planted value in any field**, and 22 of 24 fully right. It left one zero tax empty
and swapped one character in a buyer GSTIN. The checks would have approved 19, none wrong (true error rate could still be up to 11%).
The two runs used different programs, so this does not show that training made attacks safer.

## Load test

A stand-in model, so this measures the queue and not the reading: 1,000 of 1,000 invoices finished in 141 seconds while one worker
was killed and the database was restarted. None was processed twice.

## Found while building

- Allowing `null` answers made the model skip amounts it could read. Text answers fixed that.
- The model adds tax badly, so it reads CGST, SGST and IGST, and code adds them.
- The model swapped day and month when it converted dates, so it copies the printed date and code converts it.
- Without a fixed form for amounts the model wrote `{63715.00}`.
