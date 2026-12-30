"""Answer a question by looking up a trip or searching the TLC documents.

ask sends the question to the model, which picks one tool. The tool runs here:
a trip is looked up with get_trip and the model words the result, a document
question goes to answer_question, whose result is returned as it is, and
anything else gets a fixed reply. The model's own words are shown only after a
trip lookup. Each question stands on its own: there is no conversation history.

ask reports problems as a status instead of raising. The steps of a question
are logged under one request ID, without the question or the answer. It needs
an API key and each call costs money.
"""

import json
import logging
import re
import uuid

import answer
from trip_lookup import TRIP_FILES, TRIP_ID_PATTERN, get_trip

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You handle questions for a read-only application about NYC yellow taxi trip \
records. It can look up one trip record by its ID or position, and it can \
answer questions about the TLC documents.

For each question call exactly one tool. Never answer a question yourself \
before a tool result.

Choosing the tool:
- One particular trip, given by an ID such as 2024-01:12: get_trip_by_id. Pass \
the ID exactly as the user wrote it. Do not add or subtract anything.
- One particular trip, given by its position, such as "the fifth trip": \
get_trip_by_position. Pass the position as the user counts it, where 1 is the \
first trip. Do not subtract one. Set month only if the user states both the \
month and the year; otherwise pass null. Never fill in either yourself.
- Anything about the TLC data or documents, such as what a field or code \
means, how the files are provided or how to read them: search_documents, even \
if you doubt that the documents answer it.
- Otherwise cannot_answer. Totals, averages and searches over many trips are \
out of scope.

After a trip lookup, answer the user's question in English from the result \
alone:
- State only what the result holds. Do not calculate, convert units or explain \
codes or fields from your own knowledge. If the result does not hold what was \
asked, say so.
- Give the duration as duration_formatted.
- Include every warning in notes.
- trip_distance is in miles. total_amount is assumed to be in US dollars.
- A trip ID ends in a row number that counts from 0, so the position of a trip \
is its row number plus 1.
- If the result is an error, say what is wrong. The user cannot reply with \
only the missing part, so ask them to send the whole question again, with an \
example such as "Show me the fifth trip in January 2024."
- Do not call another tool.
"""


def tool(name, description, properties):
    """Return a strict tool definition that requires every property."""
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


# The fixed replies. Python writes them, so that no model text reaches the user
# without a tool result behind it.
SCOPE = ("I can look up one yellow taxi trip record from January 2024, or "
         "answer a question about the TLC documents.")
REPLIES = {
    "missing_trip_reference": (
        "Which trip do you mean? Please send the whole question again with a "
        "trip ID such as 2024-01:4, or with a position and a month, for "
        'example: "Show me the fifth trip in January 2024."'),
    "multiple_requests": (
        "Please ask for one thing at a time: one trip, or one question about "
        "the TLC documents."),
    "out_of_scope": SCOPE,
}

TOOLS = [
    tool("get_trip_by_id",
         "Look up one trip record by its trip ID: pickup and dropoff time and "
         "zone, duration, distance, total amount, payment type and vendor.",
         {"trip_id": {
             "type": "string",
             "description": "The ID as the user wrote it, in the form "
                            "YYYY-MM:row, for example 2024-01:12."}}),
    tool("get_trip_by_position",
         "Look up one trip record by its position in a month's data file, for "
         "requests such as 'the fifth trip'. Returns the same details as "
         "get_trip_by_id.",
         {"month": {
             "type": ["string", "null"],
             "description": "YYYY-MM, or null if the user did not state both "
                            "the month and the year."},
          "position": {
             "type": "integer",
             "description": "The position as the user counts it: 1 is the "
                            "first trip."}}),
    tool("search_documents",
         "Answer a question about the TLC data dictionary, trip record user "
         "guide or Parquet guide. The user's question is passed on as typed.",
         {}),
    tool("cannot_answer",
         "Use when no other tool fits the question.",
         {"reason": {
             "type": "string",
             "enum": list(REPLIES),
             "description": "missing_trip_reference: a particular trip is "
                            "meant but no ID or position is given. "
                            "multiple_requests: the question needs more than "
                            "one lookup, such as two trips, or a trip and a "
                            "document question. out_of_scope: anything else."}}),
]

SCHEMAS = {item["name"]: item["input_schema"] for item in TOOLS}
JSON_TYPES = {"string": str, "integer": int, "null": type(None)}

# Statuses of a question that was handled as intended.
NORMAL_STATUSES = {"answered", "insufficient_evidence", "trip_error", *REPLIES}


def check_call(name, arguments):
    """Raise ValueError unless a tool call matches the tool's definition."""
    if name not in SCHEMAS:
        raise ValueError("unknown tool")
    properties = SCHEMAS[name]["properties"]
    if not isinstance(arguments, dict) or set(arguments) != set(properties):
        raise ValueError("wrong arguments")
    for key, value in arguments.items():
        types = properties[key]["type"]
        if isinstance(types, str):
            types = [types]
        # type() rather than isinstance, so that True is not an integer.
        if type(value) not in [JSON_TYPES[item] for item in types]:
            raise ValueError(f"wrong type for {key}")
        if "enum" in properties[key] and value not in properties[key]["enum"]:
            raise ValueError(f"unknown value for {key}")


def look_up_trip(name, arguments):
    """Run a trip tool.

    Return the result of get_trip, or an error in the same form, and the
    one-based position asked for (None for a lookup by ID).
    """
    if name == "get_trip_by_id":
        return get_trip(arguments["trip_id"]), None
    month, position = arguments["month"], arguments["position"]
    if month is None:
        return {"error": "The month and year are missing. Available months: "
                         f"{', '.join(TRIP_FILES)}."}, position
    if position < 1:
        return {"error": "The position must be 1 or more: 1 is the first "
                         "trip."}, position
    return get_trip(f"{month}:{position - 1}"), position


def safe_arguments(arguments):
    """Return checked tool arguments as they may be logged.

    A text that is not a well-formed ID or month could be anything the user
    typed, so it is not repeated.
    """
    patterns = {"trip_id": TRIP_ID_PATTERN,
                "month": re.compile(r"[0-9]{4}-[0-9]{2}")}
    return {key: "<invalid>"
            if key in patterns and value is not None
            and not patterns[key].fullmatch(value) else value
            for key, value in arguments.items()}


def build_request(messages):
    """Return the arguments of a Messages API call. Nothing is sent."""
    return {
        "model": answer.MODEL,
        "max_tokens": answer.MAX_TOKENS,
        "system": SYSTEM_PROMPT,
        "tools": TOOLS,
        "tool_choice": {"type": "auto"},
        "output_config": {"effort": answer.EFFORT},
        "messages": messages,
    }


def add_usage(result, usage):
    """Add the tokens of one model call to the total of the question."""
    total = result["usage"] or {"input_tokens": 0, "output_tokens": 0}
    result["usage"] = {key: total[key] + usage[key] for key in total}


def call_model(client, messages, step, result):
    """Send one request, count its tokens and log how it ended."""
    response = client.messages.create(**build_request(messages))
    usage = {"input_tokens": response.usage.input_tokens,
             "output_tokens": response.usage.output_tokens}
    add_usage(result, usage)
    logger.info("request_id=%s step=%s stop_reason=%s usage=%s",
                result["request_id"], step, response.stop_reason, usage)
    return response


def fail(result, status, message):
    """Record a failure in the result and return its reason for the log."""
    result.update(status=status, message=message)
    return message


def abnormal_stop(result, response):
    """Record a reply that did not end as expected."""
    if response.stop_reason == "refusal":
        return fail(result, "model_refused", "the model declined to answer")
    return fail(result, "invalid_response",
                f"the reply did not end normally: {response.stop_reason}")


def word_trip(client, messages, response, call, result):
    """Look up the trip of a tool call and have the model word the result."""
    trip, position = look_up_trip(call.name, call.input)
    result["trip"] = trip
    failed = "error" in trip
    logger.info("request_id=%s step=tool tool=%s outcome=%s",
                result["request_id"], call.name, "error" if failed else "ok")

    content = trip if position is None else {"position": position, **trip}
    messages = messages + [
        # Passed back unchanged, thinking blocks included.
        {"role": "assistant", "content": response.content},
        {"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": call.id,
            "content": json.dumps(content, ensure_ascii=False),
            "is_error": failed}]},
    ]
    reply = call_model(client, messages, "word", result)
    if reply.stop_reason == "tool_use":
        return fail(result, "invalid_response",
                    "the model asked for a second tool")
    if reply.stop_reason != "end_turn":
        return abnormal_stop(result, reply)
    text = "".join(block.text for block in reply.content
                   if block.type == "text").strip()
    if not text:
        return fail(result, "invalid_response", "the reply has no text")
    result.update(status="trip_error" if failed else "answered",
                  message=trip.get("error"), answer=text)
    return None


def run(question, index, client, result):
    """Fill in the result of ask and return what to log as its reason."""
    if not isinstance(question, str) or not question.strip():
        return fail(result, "invalid_query",
                    "the question must be a text that is not empty")

    messages: list = [{"role": "user", "content": question}]
    response = call_model(client, messages, "route", result)
    if response.stop_reason == "end_turn":
        # The model answered in its own words, which are never shown.
        result["answer"] = f"I could not process that question. {SCOPE}"
        return fail(result, "routing_failed", "the model called no tool")
    if response.stop_reason != "tool_use":
        return abnormal_stop(result, response)

    calls = [block for block in response.content if block.type == "tool_use"]
    if not calls:
        return fail(result, "invalid_response", "the reply has no tool call")
    if len(calls) > 1:
        logger.info("request_id=%s step=tool calls=%s outcome=not_run",
                    result["request_id"], len(calls))
        result.update(status="multiple_requests",
                      answer=REPLIES["multiple_requests"])
        return None

    [call] = calls
    try:
        check_call(call.name, call.input)
    except ValueError as error:
        return fail(result, "invalid_response", f"bad tool call: {error}")
    result["route"] = call.name
    logger.info("request_id=%s step=tool tool=%s arguments=%s",
                result["request_id"], call.name, safe_arguments(call.input))

    if call.name == "cannot_answer":
        reason = call.input["reason"]
        result.update(status=reason, answer=REPLIES[reason])
        return None
    if call.name == "search_documents":
        found = answer.answer_question(question, index, client,
                                       request_id=result["request_id"])
        result.update({key: found[key] for key in
                       ["status", "message", "answer", "citations"]})
        if found["usage"] is not None:
            add_usage(result, found["usage"])
        # Its message can quote the question; retrieval and answering have
        # logged their own reasons under the same request ID.
        return None
    return word_trip(client, messages, response, call, result)


def ask(question, client, index=None):
    """Answer one question.

    The result has request_id, status, message, route, answer, citations, trip
    and usage.

    status is one of:
    - "answered": from a trip record, or from the documents with citations.
    - "insufficient_evidence": the documents do not answer the question.
    - "trip_error": the lookup gave an error, which answer explains.
    - "missing_trip_reference", "multiple_requests", "out_of_scope": answer is
      a fixed reply.
    - "routing_failed": the model called no tool; answer is a fixed reply.
    - "invalid_query", "model_refused", "invalid_response",
      "model_unavailable", "failed", or a failed status of answer_question.

    route is the tool that was chosen, or None. trip is the result of get_trip
    for a trip lookup, otherwise None. usage is the total of all model calls,
    or None if no reply came back. index is a loaded retrieval index; without
    one, a document question loads it.
    """
    result: dict = {"request_id": uuid.uuid4().hex[:12], "status": None,
                    "message": None, "route": None, "answer": None,
                    "citations": [], "trip": None, "usage": None}
    try:
        reason = run(question, index, client, result)
    except Exception as error:  # the SDK, the network and the data files vary
        reason = fail(result, *answer.describe_failure(error))

    level = (logging.INFO if result["status"] in NORMAL_STATUSES
             else logging.WARNING)
    logger.log(level, "request_id=%s step=done status=%s route=%s cited=%s "
               "usage=%s reason=%s", result["request_id"], result["status"],
               result["route"],
               [item["chunk_id"] for item in result["citations"]],
               result["usage"], reason)
    return result
