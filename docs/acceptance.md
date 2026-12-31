# End-to-end acceptance

The [web page](../README.md#web-page) is checked in two parts: offline, and in a browser with the real model.

Status: passed. The owner confirmed the browser checks and passed the gate on 2026-12-30.

## Offline checks (2026-12-30)

None of these sent a request to the Anthropic API.

| Check | How | Result |
|---|---|---|
| Page behaviour | `python -m tests.test_app`: statuses, empty input, the question as typed, citations, hidden reasons, duplicate presses, one question at a time | 17 of 17 passed |
| Real agent, index and trip data | The last two checks of `tests/test_app.py`, with a fake network layer | The passage shown equals the chunk in the knowledge base; the record shown equals `get_trip` |
| Existing tests | The other ten test files | All passed |
| Types | `pyright` | 0 errors |
| Rebuild | `extract.py`, `clean.py`, `chunk.py`, `embed.py` from the three PDFs | 38 chunks; chunk files and database content the same as before |
| Repeated presses | Three presses sent to a running server with a slow fake agent, 11 runs with different gaps | One call each time |
| No key, and a made-up key | `app.py` with `ANTHROPIC_LOG=debug` and the API address set to a closed local port | Fixed message and request ID on the page; no question or key in the log |
| Listening address | `lsof` on the running server | `127.0.0.1` only |

The repeated-press check found a defect that the page tests of that time did not: two presses arriving almost together could send the question twice, because Streamlit can stop a callback where it uses `st.session_state`. It is fixed and `tests/test_app.py` covers it.

## Browser checks with the real model

Run on 2026-12-30 with claude-opus-5-6, about US$0.10 (19,621 input and 1,029 output tokens). The owner read the answers on the page; the terminal log was checked against the expected tools and statuses. The page does not log answers, so their text is not recorded here.

| # | Input | Expected | Log | Page | Request ID |
|---|---|---|---|---|---|
| 1 | How long was trip 2024-01:0? | 0h 19m 48s; raw record below | `get_trip_by_id`, `2024-01:0`, answered | As expected | `70c05eb6a416` |
| 2 | Show me the fifth trip in January 2024. | Trip 2024-01:4, 0h 6m 6s | `get_trip_by_position`, month `2024-01`, position 5, answered | As expected | `835bf3620458` |
| 3 | Show me trip 2024-01:99. | The warning that the total amount is negative | `get_trip_by_id`, `2024-01:99`, answered | As expected | `fc2e647bb995` |
| 4 | What does payment_type 4 mean? | Dispute; cites the data dictionary, page 1 | `search_documents`, answered, cites `data_dictionary:payment_type` | As expected | `dded7158b617` |
| 5 | What is the base fare per mile for a yellow taxi? | Not enough evidence; no citations | `search_documents`, insufficient_evidence, nothing cited | As expected | `20d5ec208a54` |
| 6 | What is the weather in New York? | The fixed out-of-scope reply | `cannot_answer`, out_of_scope, one model call | As expected | `f256bc463d69` |
| 7 | (empty) | A prompt to type a question; no log line | No line, as expected | As expected | none |

The log has six requests, each once, with no warning and no question or answer text.

Also seen by the owner on the page, on the same questions:

- The spinner is shown, Ask is disabled while waiting, and the last result is cleared.
- Pressing Ask twice quickly gives one request in the log.
- Amounts with `$` are shown as text, not as a formula.
- Long passages wrap inside their box.
- Each request ID on the page is in the terminal log.

## Not checked in the browser

The failure messages, such as a missing key or knowledge base, are covered by `tests/test_app.py`. The missing key was also tried against a running server by a script. None of them was looked at in a browser.
