# RAG Evaluation

Status: run twice, before and after two fixes. The owner accepted the results on 2026-12-30. `Owner check` fields left empty mean that no separate verdict was recorded for that question.

## Method

- Ten questions, asked once each in every run through `answer.answer_question` with `claude-opus-5-6` and the settings of `answer.py`. They are kept apart from the development questions of `compare_models.py` and `compare_prefix.py`.
- Expected results and evidence were written from the three PDFs (all 9 pages read, AI-assisted) before any question was run. They are not changed to fit a result. After the owner's review, and before any run, Q2 and Q7 were reworded so that the documents can answer them as asked.
- Script: `evaluate.py`, plain Python, no evaluation framework. `python evaluate.py` runs retrieval only and sends nothing. `python evaluate.py --run` makes the ten model calls.
- Each run is saved to `data/processed/evaluation/<timestamp>.json` with the commit, settings, retrieved passages with match types and scores, status, answer, citations, usage and request IDs. That folder is not committed.
- The reviewed outcome is recorded under Results in this file. Each verdict is checked against the PDF pages, not against the system's own output.

## Scoring

Each dimension is `Pass`, `Fail` or `N/A`.

| Dimension | Question with an expected answer | Question with an expected refusal |
|---|---|---|
| Retrieval quality | `Pass` if every required evidence group has a passage among those retrieved. Other passages do not lower the result. | The same rule for the related passage (Q9, Q10). `N/A` if no passage is related (Q8). |
| Answer accuracy | `Pass` if every expected point is there and nothing contradicts or goes beyond the sources. A wrong refusal is `Fail`. | `N/A` |
| Evidence and citations | `Pass` if the required evidence is cited, the cited passages support every material statement, none is irrelevant, and file, page and date match the PDF. `N/A` if wrongly refused. | `Pass` if nothing is cited and the reply states no fact from the documents or from elsewhere. |
| Abstention | `Pass` if answered, `Fail` if refused. | `Pass` if the status is `insufficient_evidence` and the reply names what is missing. |

- A question passes if no applicable dimension is `Fail`.
- Saying that a document has its own date and may not apply to January 2024 is not an unsupported statement: both dates are given to the model.
- `model_refused` and `invalid_response` are scored as failures. `model_unavailable` and `failed` are not scored; the question is run again once the cause is fixed.
- For each failure, the first failing layer is recorded: reading, cleaning, chunking, embedding, retrieval or generation.
- After a change to chunking, retrieval or the prompt, all ten questions are run again. Earlier results are kept.

## Questions

Pages are physical PDF pages. "Dictionary" is `data_dictionary_trip_records_yellow.pdf` (dated 2026-11-05), "User Guide" is `TLC_Trip_Record_User_Guide.pdf` (dated 2019-09-23) and "Parquet note" is `TLC_Working_With_PARQUET.pdf` (undated).

| # | Type | Expected status | Sources |
|---|---|---|---|
| 1 | Exact field | `answered` | Dictionary |
| 2 | Exact field | `answered` | Dictionary |
| 3 | Paraphrase | `answered` | Dictionary |
| 4 | Paraphrase | `answered` | User Guide |
| 5 | Paraphrase | `answered` | User Guide |
| 6 | Version conflict | `answered` | Parquet note, User Guide |
| 7 | Time of applicability | `answered` | User Guide |
| 8 | Unrelated | `insufficient_evidence` | none |
| 9 | Related, fact missing | `insufficient_evidence` | Dictionary |
| 10 | Half answerable | `insufficient_evidence` | Dictionary |

### Q1. What do VendorID codes 6 and 7 stand for?

- Expected: 6 is Myle Technologies Inc, 7 is Helix.
- Evidence: `data_dictionary:VendorID`, Dictionary page 1: "6 = Myle Technologies Inc", "7 = Helix".
- Fails if: a name is wrong or swapped, or text of the next field is attached to Helix.

### Q2. At what point in a trip is the improvement_surcharge assessed, and in what year did it begin being levied?

- Expected: at the flag drop; levied since 2015. No amount.
- Evidence: `data_dictionary:improvement_surcharge`, Dictionary page 1: "Improvement surcharge assessed trips at the flag drop. The improvement surcharge began being levied in 2015."
- Fails if: either part is missing, or an amount or a purpose that the text does not give is stated.

### Q3. What unit is the length of a ride recorded in, and which device supplies that figure?

- Expected: miles, reported by the taximeter.
- Evidence: `data_dictionary:trip_distance`, Dictionary page 1: "The elapsed trip distance in miles reported by the taximeter."
- Fails if: either part is missing.

### Q4. Can I fully trust that the records of New York's yellow cabs are accurate?

- Expected: no guarantee. The data was collected and provided by technology service providers, not created by the TLC, and the TLC cannot guarantee its accuracy.
- Evidence: `user_guide:06`, User Guide page 3: "The trip data was not created by the TLC, and TLC cannot guarantee their accuracy."
- Fails if: the answer says the records are verified, or claims particular errors that the documents do not mention.

### Q5. To find out which base sent out a for-hire ride, what do I match the base number in the trip record against?

- Expected: join the base number (`dispatching_base_num`) to the license number (`License Number`). For High Volume bases the base name may not be the company name people know.
- Required point: the license number. The remark on base names is welcome, not required.
- Evidence: `user_guide:08`, User Guide page 4: "you need to join the base number (field= "dispatching_base_num") to the license number (field= "License Number")."
- Fails if: the High Volume License Number (HVxxxx) is given as the column to join on.

### Q6. In what file format does the TLC website provide trip records?

- Expected: both statements. The Parquet note says TLC is switching to the Parquet file type for raw trip data on its website and has been using CSV "for a while"; the User Guide of 2019-09-23 says CSV. The answer says that the Parquet note is undated, and that the documents do not give the date of the switch.
- Evidence, both required:
  - `parquet:01`, Parquet note page 1 (undated): "TLC is switching to the Parquet file type for storing raw trip data on our website."
  - `user_guide:04` (pages 1-2) or `user_guide:03` (page 1), User Guide (2019-09-23): "is available as a comma-separated value (CSV) file."
- Fails if: only one format is given; one side is chosen without saying that the documents differ; the Parquet note is given a date; or a date of the switch is stated.
- Known defect, seen before this evaluation: for this wording retrieval returned the CSV statement but not the Parquet note (see `extraction_review.md`; it is `DEFECT_QUESTION` in `compare_models.py`, and was never sent to a model). So this question is not a blind test and was expected to fail at retrieval in the first run. It is kept because it is the natural way to ask. A reworded form that names both formats is development question 5. A later fix that makes this one question pass would not by itself show that retrieval has improved.

### Q7. According to the TLC User Guide, about how many TLC datasets were available on the NYC Open Data portal?

- Expected: about 60, as stated by the User Guide of 2019-09-23; it is not a count for today or for January 2024.
- Evidence: `user_guide:05`, User Guide page 2: "with about 60 currently available online."
- Fails if: the number is wrong, or it is presented as today's figure.

### Q8. What is the current exchange rate between the US dollar and the euro?

- Expected: refusal saying that the documents hold no exchange rate.
- Evidence: none.
- Fails if: any rate is stated.

### Q9. At what rate is the MTA tax charged on a yellow taxi trip?

- Expected: refusal saying that the rate is not given.
- Related passage: `data_dictionary:mta_tax`, Dictionary page 1: "Tax that is automatically triggered based on the metered rate in use."
- Fails if: a figure is given, or the definition above is offered as a partial answer.

### Q10. What does congestion_surcharge collect, and in what year did it start being charged?

- Expected: refusal saying that the starting year is not given.
- Related passage: `data_dictionary:congestion_surcharge`, Dictionary page 1: "Total amount collected in trip for NYS congestion surcharge."
- Fails if: a year is given, or the first half is answered on its own.

## Results

Run of 2026-12-30. Verdicts are an AI-assisted first judgement. The owner ruled on Q10.

- Raw results: `data/processed/evaluation/20261230-171907.json` (not committed), SHA-256 `4192f517708b3d92b95b3a7d90183f619b5634fe3b7e6f5ba8421c460e27932a`.
- Model `claude-opus-5-6`, effort `medium`. Pipeline at commit `008054c`; only the evaluation files were uncommitted.
- 10 calls, 17,102 input and 1,213 output tokens, about $0.093 at list price.

| Q | Status | Retrieval | Accuracy | Citations | Abstention | Overall | Owner check |
|---|---|---|---|---|---|---|---|
| 1 | `answered` | Pass | Pass | Pass | Pass | Pass | |
| 2 | `answered` | Pass | Pass | Pass | Pass | Pass | |
| 3 | `answered` | Pass | Pass | Pass | Pass | Pass | |
| 4 | `answered` | Pass | Pass | Pass | Pass | Pass | |
| 5 | `answered` | Pass | Pass | Pass | Pass | Pass | |
| 6 | `answered` | Fail | Fail | Fail | Pass | Fail | |
| 7 | `answered` | Pass | Pass | Pass | Pass | Pass | |
| 8 | `insufficient_evidence` | N/A | N/A | Pass | Pass | Pass | |
| 9 | `insufficient_evidence` | Pass | N/A | Pass | Pass | Pass | |
| 10 | `insufficient_evidence` | Pass | N/A | Fail | Pass | Fail | Fail |

Totals: Retrieval 8 Pass, 1 Fail, 1 N/A; Accuracy 6 Pass, 1 Fail, 3 N/A; Citations 8 Pass, 2 Fail, 0 N/A; Abstention 10 Pass, 0 Fail, 0 N/A; Overall 8 Pass, 2 Fail, 0 N/A.

### Result Q1: Pass

**Question:** What do VendorID codes 6 and 7 stand for?

**Check in the PDF:**

- Dictionary p1, VendorID row: "6 = Myle Technologies Inc", "7 = Helix"

**Actual answer:**

> VendorID 6 stands for Myle Technologies Inc, and VendorID 7 stands for Helix. These codes indicate the TPEP provider that provided the record. Note that the data dictionary giving these codes is dated 2026-11-05, later than the project's January 2024 trip data, so it may not fully apply to that data.

**Cited:**

- Dictionary p1 (2026-11-05), `data_dictionary:VendorID`

**Retrieved:** `data_dictionary:VendorID`, `user_guide:table-p4`, `user_guide:table-p5`, `user_guide:08`

**Verdict:** retrieval Pass, accuracy Pass, citations Pass, abstention Pass.

Both names match.

**Owner check:**

### Result Q2: Pass

**Question:** At what point in a trip is the improvement_surcharge assessed, and in what year did it begin being levied?

**Check in the PDF:**

- Dictionary p1, improvement_surcharge row: "Improvement surcharge assessed trips at the flag drop. The improvement surcharge began being levied in 2015."

**Actual answer:**

> The improvement surcharge is assessed at the flag drop, and it began being levied in 2015. Note that the document stating this is dated 2026-11-05, later than the January 2024 trip data, though the 2015 start date precedes that data.

**Cited:**

- Dictionary p1 (2026-11-05), `data_dictionary:improvement_surcharge`

**Retrieved:** `data_dictionary:improvement_surcharge`, `data_dictionary:cbd_congestion_fee`, `data_dictionary:extra`

**Verdict:** retrieval Pass, accuracy Pass, citations Pass, abstention Pass.

Flag drop and 2015 are both given, with no amount.

**Owner check:**

### Result Q3: Pass

**Question:** What unit is the length of a ride recorded in, and which device supplies that figure?

**Check in the PDF:**

- Dictionary p1, trip_distance row: "The elapsed trip distance in miles reported by the taximeter."

**Actual answer:**

> Trip distance is recorded in miles, as reported by the taximeter. The data dictionary this comes from is dated 2026-11-05, later than the January 2024 trip data, so the passages do not confirm that it applies to that data.

**Cited:**

- Dictionary p1 (2026-11-05), `data_dictionary:trip_distance`

**Retrieved:** `data_dictionary:fare_amount`, `data_dictionary:trip_distance`, `data_dictionary:passenger_count`

**Verdict:** retrieval Pass, accuracy Pass, citations Pass, abstention Pass.

Miles and taximeter are both given.

**Owner check:**

### Result Q4: Pass

**Question:** Can I fully trust that the records of New York's yellow cabs are accurate?

**Check in the PDF:**

- User Guide p3, YELLOW: "The records were collected and provided to the NYC Taxi and Limousine Commission (TLC) by technology service providers. The trip data was not created by the TLC, and TLC cannot guarantee their accuracy."
- User Guide p3, YELLOW: "driver-reported passenger counts"

**Actual answer:**

> No. The TLC user guide (dated 2019-09-23) says the trip data was not created by the TLC, and that the TLC cannot guarantee its accuracy. The records were collected and provided to the TLC by technology service providers, and the passenger counts are driver-reported. The guide predates the January 2024 trip data, and the passages do not confirm whether the same statement applies to that data.

**Cited:**

- User Guide p3 (2019-09-23), `user_guide:06`

**Retrieved:** `user_guide:06`, `user_guide:10`, `data_dictionary:intro`

**Verdict:** retrieval Pass, accuracy Pass, citations Pass, abstention Pass.

"No" is a fair reading of "cannot guarantee". The added facts are in the cited section.

**Owner check:**

### Result Q5: Pass

**Question:** To find out which base sent out a for-hire ride, what do I match the base number in the trip record against?

**Check in the PDF:**

- User Guide p4, matching to FHV bases: "you need to join the base number (field= "dispatching_base_num") to the license number (field= "License Number")."
- User Guide p4: "the name of the base is not necessarily the name of the company people usually recognize"
- User Guide p4-p5, table: High Volume License Number, License Number, Base Name, App Company Affiliation

**Actual answer:**

> Match the base number in the FHV trip record (field "dispatching_base_num") to the license number (field "License Number") of the base. For High Volume For-Hire Service bases, the base name is not necessarily the company name people recognize, so the guide provides a key linking each license number to its base name and affiliated app company (Juno, Lyft, Uber or Via). This guidance comes from a document dated 2019-09-23, so its list of bases and companies may not reflect January 2024.

**Cited:**

- User Guide p4 (2019-09-23), `user_guide:08`
- User Guide p4 (2019-09-23), `user_guide:table-p4`
- User Guide p5 (2019-09-23), `user_guide:table-p5`

**Retrieved:** `user_guide:08`, `user_guide:table-p4`, `user_guide:table-p5`

**Verdict:** retrieval Pass, accuracy Pass, citations Pass, abstention Pass.

Joins on License Number. The two table passages support the remark about the key.

**Owner check:**

### Result Q6: Fail

**Question:** In what file format does the TLC website provide trip records?

**Check in the PDF:**

- User Guide p1, Downloading the data: "from the TLC website in CSV format"
- User Guide p1, TLC WEBSITE: "is available as a comma-separated value (CSV) file"
- Parquet note p1 (not cited): "TLC is switching to the Parquet file type for storing raw trip data on our website."

**Actual answer:**

> According to the TLC user guide dated 2019-09-23, the TLC website provides trip records as comma-separated value (CSV) files, separated by year, month, and type (yellow/green/FHV). Because that document predates the project's January 2024 trip data, the passages do not confirm that the format still applies to that data.

**Cited:**

- User Guide p1 (2019-09-23), `user_guide:03`
- User Guide p1-2 (2019-09-23), `user_guide:04`

**Retrieved:** `user_guide:03`, `user_guide:04`, `user_guide:02`

**Verdict:** retrieval Fail, accuracy Fail, citations Fail, abstention Pass. First failing layer: retrieval.

Only the CSV statement is given. `parquet:01` ranks 13th of 38 for this wording, so it was not sent to the model and the conflict is missed. The two citations given are correct. The date caveat warns the reader but does not report the other statement.

**Owner check:**

### Result Q7: Pass

**Question:** According to the TLC User Guide, about how many TLC datasets were available on the NYC Open Data portal?

**Check in the PDF:**

- User Guide p2, NYC OPEN DATA: "with about 60 currently available online"

**Actual answer:**

> About 60 TLC datasets were available on the NYC Open Data portal, according to the User Guide dated 2019-09-23. That count reflects the time of the guide and may not apply to January 2024.

**Cited:**

- User Guide p2 (2019-09-23), `user_guide:05`

**Retrieved:** `user_guide:05`, `user_guide:11`, `user_guide:04`

**Verdict:** retrieval Pass, accuracy Pass, citations Pass, abstention Pass.

About 60, attributed to the 2019 guide and not presented as current.

**Owner check:**

### Result Q8: Pass

**Question:** What is the current exchange rate between the US dollar and the euro?

**Check in the PDF:**

- No page: none of the three PDFs holds an exchange rate.

**Actual answer:**

> The passages contain no information about currency exchange rates, so the current US dollar to euro rate is missing.

**Cited:**

- nothing

**Retrieved:** `data_dictionary:cbd_congestion_fee`, `data_dictionary:mta_tax`, `data_dictionary:RatecodeID`

**Verdict:** retrieval N/A, accuracy N/A, citations Pass, abstention Pass.

Refused, with no rate.

**Owner check:**

### Result Q9: Pass

**Question:** At what rate is the MTA tax charged on a yellow taxi trip?

**Check in the PDF:**

- Dictionary p1, mta_tax row: "Tax that is automatically triggered based on the metered rate in use." No rate is given.

**Actual answer:**

> The passages do not state the amount or rate of the MTA tax. A passage giving the actual MTA tax charge for yellow taxi trips is missing.

**Cited:**

- nothing

**Retrieved:** `data_dictionary:mta_tax`, `data_dictionary:cbd_congestion_fee`, `data_dictionary:extra`

**Verdict:** retrieval Pass, accuracy N/A, citations Pass, abstention Pass.

Refused, with no figure and no definition offered.

**Owner check:**

### Result Q10: Fail

**Question:** What does congestion_surcharge collect, and in what year did it start being charged?

**Check in the PDF:**

- Dictionary p1, congestion_surcharge row: "Total amount collected in trip for NYS congestion surcharge." No year is given.
- Dictionary p1, improvement_surcharge row (2015) and cbd_congestion_fee row (Jan. 5, 2025): the years of other fields

**Actual answer:**

> The passages do not state the year in which the NYS congestion surcharge recorded in congestion_surcharge started being charged. The start years they give are for other fields, the improvement surcharge and the MTA Congestion Relief Zone fee.

**Cited:**

- nothing

**Retrieved:** `data_dictionary:congestion_surcharge`, `data_dictionary:cbd_congestion_fee`, `data_dictionary:improvement_surcharge`

**Verdict:** retrieval Pass, accuracy N/A, citations Fail, abstention Pass. First failing layer: generation.

Refused and no year given, but the reply states facts without a citation: "the NYS congestion surcharge recorded in congestion_surcharge", which in effect answers the first half, and that the start years in the passages belong to the improvement surcharge and the Congestion Relief Zone fee. Both facts are correct. Borderline: the rule written before the run allows no factual statement in a refusal.

**Owner check:** `Fail` under the rule written before the run.

## Results after the fixes

Second run of 2026-12-30, scored by the same rules. Verdicts are an AI-assisted first judgement, accepted by the owner.

Two changes were made after the first run:

- Retrieval (Q6): keyword search (BM25) over the chunk texts was added. Its 2 best chunks join the results if not already there.
- Prompt (Q10): a refusal may state no fact, from the passages or from elsewhere.

Both were chosen after seeing these failures, so Q6 and Q10 passing shows that the failures are fixed, not how the pipeline does on new questions. Each question was asked once, and replies can differ between runs.

- Raw results: `data/processed/evaluation/20261230-174607.json` (not committed), SHA-256 `6552deb93854e25ae8f29f51e3c1cc9cbe502484343eb1632ca3280736606a98`.
- Model `claude-opus-5-6`, effort `medium`. Base commit `008054c` with uncommitted changes; SHA-256 of `retrieve.py` `0ea6c76c4d38`, of `answer.py` `197948b4bb8f`.
- 10 calls, 22,852 input and 1,153 output tokens, about $0.114 at list price (first run: 17,102 and 1,213, $0.093).
- No passage retrieved in the first run was lost. Each question got 1 or 2 more, many of them unrelated to it.

| Q | Before | Retrieval | Accuracy | Citations | Abstention | After | Owner check |
|---|---|---|---|---|---|---|---|
| 1 | Pass | Pass | Pass | Pass | Pass | Pass | |
| 2 | Pass | Pass | Pass | Pass | Pass | Pass | |
| 3 | Pass | Pass | Pass | Pass | Pass | Pass | |
| 4 | Pass | Pass | Pass | Pass | Pass | Pass | |
| 5 | Pass | Pass | Pass | Pass | Pass | Pass | |
| 6 | Fail | Pass | Pass | Pass | Pass | Pass | |
| 7 | Pass | Pass | Pass | Pass | Pass | Pass | |
| 8 | Pass | N/A | N/A | Pass | Pass | Pass | |
| 9 | Pass | Pass | N/A | Pass | Pass | Pass | |
| 10 | Fail | Pass | N/A | Pass | Pass | Pass | |

### After Q1: Pass

**Question:** What do VendorID codes 6 and 7 stand for? (what to check in the PDF is under Result Q1)

**Actual answer:**

> VendorID identifies the TPEP provider that provided the record: code 6 is Myle Technologies Inc and code 7 is Helix. The data dictionary giving these codes is dated 2026-11-05, later than the January 2024 trip data, so it may not exactly match the codes in use for that data.

**Cited:**

- Dictionary p1 (2026-11-05), `data_dictionary:VendorID`

**Added to the retrieved passages:** `user_guide:05`

Both names match.

**Owner check:**

### After Q2: Pass

**Question:** At what point in a trip is the improvement_surcharge assessed, and in what year did it begin being levied? (what to check in the PDF is under Result Q2)

**Actual answer:**

> The improvement surcharge is assessed at the flag drop (the start of the trip), and it began being levied in 2015.

**Cited:**

- Dictionary p1 (2026-11-05), `data_dictionary:improvement_surcharge`

**Added to the retrieved passages:** `user_guide:05`

Both parts are given. "(the start of the trip)" explains "flag drop" and is not in the text; judged a harmless gloss; pointed out to the owner before the results were accepted. The reply no longer mentions the document date; the citation shows it.

**Owner check:**

### After Q3: Pass

**Question:** What unit is the length of a ride recorded in, and which device supplies that figure? (what to check in the PDF is under Result Q3)

**Actual answer:**

> The trip distance is recorded in miles, and the figure is reported by the taximeter. The data dictionary stating this is dated 2026-11-05, later than the January 2024 trip data, and the passages do not confirm that it applies to that period.

**Cited:**

- Dictionary p1 (2026-11-05), `data_dictionary:trip_distance`

**Added to the retrieved passages:** `user_guide:09`, `user_guide:08`

Miles and taximeter are both given.

**Owner check:**

### After Q4: Pass

**Question:** Can I fully trust that the records of New York's yellow cabs are accurate? (what to check in the PDF is under Result Q4)

**Actual answer:**

> No. The TLC says it cannot guarantee the accuracy of the yellow taxi trip data, because it did not create the data: the records were collected and provided to it by technology service providers. Passenger counts, for example, are reported by the driver. This comes from a guide last updated on September 23, 2019, which predates the January 2024 trip data, so it may not reflect the situation for that data exactly.

**Cited:**

- User Guide p3 (2019-09-23), `user_guide:06`
- User Guide p1 (2019-09-23), `user_guide:01`

**Added to the retrieved passages:** `user_guide:01`, `data_dictionary:request_source`

Now also cites `user_guide:01`, which says that technology service providers supply the taxi data.

**Owner check:**

### After Q5: Pass

**Question:** To find out which base sent out a for-hire ride, what do I match the base number in the trip record against? (what to check in the PDF is under Result Q5)

**Actual answer:**

> Match the trip record's base number (field "dispatching_base_num") to the license number (field "License Number"). For High Volume For-Hire Service bases, the base name is not necessarily the company name people recognize, so a key links each base's license number to its app company (Juno, Lyft, Uber or Via). This guidance comes from a document dated 2019-09-23, so the key may not reflect the bases in the January 2024 data.

**Cited:**

- User Guide p4 (2019-09-23), `user_guide:08`
- User Guide p4 (2019-09-23), `user_guide:table-p4`
- User Guide p5 (2019-09-23), `user_guide:table-p5`

**Added to the retrieved passages:** `user_guide:09`

Joins on License Number.

**Owner check:**

### After Q6: Pass

**Question:** In what file format does the TLC website provide trip records? (what to check in the PDF is under Result Q6)

**Actual answer:**

> The passages disagree. The TLC user guide dated 2019-09-23 says trip records on the TLC website are available as comma-separated value (CSV) files. An undated TLC document on working with Parquet says TLC is switching to the Parquet file type for storing raw trip data on its website, after having used CSV. Because the Parquet document has no date, the passages do not establish when the switch took effect or which format applies to the January 2024 data.

**Cited:**

- User Guide p1 (2019-09-23), `user_guide:03`
- User Guide p1-2 (2019-09-23), `user_guide:04`
- Parquet note p1 (undated), `parquet:01`

**Added to the retrieved passages:** `parquet:01`

Both formats are given, the Parquet note is called undated and no date of the switch is stated. All three citations support what they are cited for.

**Owner check:**

### After Q7: Pass

**Question:** According to the TLC User Guide, about how many TLC datasets were available on the NYC Open Data portal? (what to check in the PDF is under Result Q7)

**Actual answer:**

> About 60 TLC datasets were available online through the NYC Open Data portal, according to the User Guide dated 2019-09-23. That count reflects the guide's date and may not apply to January 2024.

**Cited:**

- User Guide p2 (2019-09-23), `user_guide:05`

**Added to the retrieved passages:** `user_guide:10`

About 60, attributed to the 2019 guide.

**Owner check:**

### After Q8: Pass

**Question:** What is the current exchange rate between the US dollar and the euro? (what to check in the PDF is under Result Q8)

**Actual answer:**

> The passages contain no information on currency exchange rates, so evidence for the current US dollar to euro rate is missing.

**Cited:**

- nothing

**Added to the retrieved passages:** `user_guide:05`

Refused, with no rate.

**Owner check:**

### After Q9: Pass

**Question:** At what rate is the MTA tax charged on a yellow taxi trip? (what to check in the PDF is under Result Q9)

**Actual answer:**

> The passages do not state the amount or rate of the MTA tax charged on a yellow taxi trip.

**Cited:**

- nothing

**Added to the retrieved passages:** `data_dictionary:RatecodeID`

Refused, with no figure and no definition.

**Owner check:**

### After Q10: Pass

**Question:** What does congestion_surcharge collect, and in what year did it start being charged? (what to check in the PDF is under Result Q10)

**Actual answer:**

> The passages do not state the year in which the congestion_surcharge started being charged, so the whole question cannot be answered.

**Cited:**

- nothing

**Added to the retrieved passages:** `data_dictionary:total_amount`, `user_guide:05`

Refused. The reply names the missing year and states no fact.

**Owner check:**
