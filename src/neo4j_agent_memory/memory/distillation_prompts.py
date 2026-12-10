"""Prompts for statement extraction, reconciliation, and summaries."""


# --- prompts ----------------------------------------------------------------

STATEMENTS_PROMPT = """\
You maintain the long-term memory of an AI assistant. You are given one message \
that the user wrote to the assistant, with the date it was written. Record what a \
careful assistant would need to remember from it later.

Return two lists.

facts: things the message says are true about the user, their work, their plans, \
and the people and things around them. One fact per item. Include:
- concrete details: names, numbers, amounts, versions, places, people and how they \
relate to the user;
- what the user has done, decided, chosen, declined, finished or changed, and what \
is planned or due;
- what the user says they have never done, do not have or do not use. Record these \
too, keeping the wording ("has never ...");
- a new value for something that may have been stated before (a moved deadline, a \
revised number, a changed plan): record the new value as its own fact.
Do not record questions, requests for help, or what is only the assistant's \
suggestion. Skip code and general knowledge that is not about the user's situation.
For each fact give:
- statement: one self-contained sentence in the third person ("The user ..."), \
naming the things involved instead of "it" or "this project", and keeping exact \
numbers, names and dates;
- subject: what the fact is about ("first sprint", "dashboard API", "Stephen");
- attribute: what is said about it, in a few words ("end date", "average response \
time", "relationship to the user");
- value: the value stated ("March 29", "250ms", "partner of five years");
- date: the calendar date the fact refers to, as YYYY-MM-DD: when the event \
happened or will happen, or the deadline. Resolve "tomorrow", "next Friday" or \
"March 29" against the date of the message, using its year unless another is given. \
null when the fact has no specific date;
- denial: true only when the fact says the user has never done something, has no \
experience of it, or has never had or used something ("I've never written a \
route", "I have never used Docker"). false for everything else, including what \
the user wants to avoid, has not finished yet, or tried without success.

preferences: how the user wants things, of two kinds:
- instruction: a standing request about how the assistant should respond from now \
on ("always ...", "never ...", "from now on ...", "whenever I ask about X, include \
Y"). Only lasting rules, not a one-off request about the task at hand;
- preference: what the user likes, dislikes, values, avoids or puts first when \
choosing (tools, styles, approaches, budgets, ways of working or deciding).
For each give kind, category (a short topic such as "response format", "tools", \
"decision making") and statement: one self-contained sentence, for example "The \
user wants code snippets always formatted with syntax highlighting when asking \
about implementation details."

Return empty lists when the message has nothing of that kind. At most 8 facts and \
4 preferences; prefer the specific and the lasting.
"""

REPLY_CONTEXT_NOTE = """
Before the user's message you are shown the end of the assistant's message it \
replies to. Use it only to understand what the user means. When the user accepts, \
picks, confirms or turns down something the assistant proposed ("I'll go with \
that", "let's do the second one", "no, I'd rather not"), record what was accepted \
or turned down by its name, as said by the user. Record nothing else from the \
assistant's message: its advice is not a fact about the user.
"""

DECISIONS_NOTE = """
Return a third list.

decisions: choices the user makes or weighs in this message: picking one option \
over others, adopting a tool, plan or approach, accepting or declining an offer, \
agreeing to something, or changing an earlier choice. For each give:
- statement: one self-contained sentence in the third person ("The user decided \
to use the HTML5 validation API to validate the form fields.");
- chosen: what was picked, in a few words ("HTML5 validation API");
- alternatives: the other options named in the exchange that the user passed \
over; an empty list when none are named;
- reason: why, in a few words, when the user says so; else null;
- status: "decided" when the user commits to the choice, "considering" when they \
are still weighing it;
- date: the calendar date the choice takes effect or the chosen thing is to \
happen, as YYYY-MM-DD, resolved like the dates of facts; null when none is given.
Record a choice once, as a decision, and do not repeat it among the facts. A \
report of what exists, what happened or what is planned, with no choice between \
options in it, is a fact. At most 3 decisions; an empty list when there are none.
"""

MISSED_DETAILS_PROMPT = """\
You maintain the long-term memory of an AI assistant. A message from the user was \
read and what it says was recorded, but some details in it were left out. You are \
given the message, its date, and the DETAILS that were missed: numbers, amounts \
and dates that the user states about their own situation.

Write one fact for each missed detail, saying what the message says it is: what \
the number counts or measures, or what happens on the date. Give each fact as \
statement (one self-contained sentence in the third person, "The user ...", that \
contains the detail itself), subject, attribute, value, date (YYYY-MM-DD when the \
fact refers to a calendar date, resolved against the date of the message; else \
null) and denial (false). Leave out a detail that turns out not to be about the \
user's situation. Return the preferences list empty.
"""

CONFLICT_SENTENCE_PROMPT = """\
At one point a user made a DENIAL: a statement that they have never done, never \
had or never used something. In the MESSAGE below, written by the same user, they \
were doing or had done that very thing. Write one sentence, in the third person, \
stating what the user said in the MESSAGE that conflicts with the DENIAL ("The \
user implemented a basic homepage route with Flask."). Write only that sentence.
"""

RECONCILE_PROMPT = """\
You keep an assistant's memory of one user consistent. NEW statements were just \
recorded from one message; EARLIER statements were recorded from earlier messages. \
Each is shown with the subject, attribute and value it records. Find the pairs of \
a NEW and an EARLIER statement that record the same attribute of the same thing, \
and say how they relate:

- "update": the NEW statement gives a different value for it, because things \
changed. The earlier value was right when it was said and is now out of date. \
Examples: the same deadline moved, the same measurement was taken again, the same \
count grew, the same task went from planned to done, one choice was replaced by \
another.
- "same": the NEW statement repeats the EARLIER value without changing it.

Two statements about the same broad topic are not a pair unless they are about \
the same attribute of the same thing: a new detail, a next step or a related task \
does not replace anything. When unsure, leave the pair out. Return an empty list \
when no pair qualifies.
"""

DENIAL_PROMPT = """\
An assistant keeps a record of what a user has said. At one point the user made a \
DENIAL: a statement that they have never done, never had or never used something. \
Below it are STATEMENTS (S1, S2, ...) recorded from what the same user said up to \
that point, and MESSAGES (M1, M2, ...) the user wrote up to that point. One of the \
messages may be the one that contains the denial itself.

Find what conflicts with the DENIAL: places where the user had done, was doing or \
was already working on the very thing the denial says they never did or had. \
Implementing it, integrating it, configuring it, using it or testing it all count, \
also when the user was asking for help with it at the time. For example, "has \
never written a Flask route" conflicts with "is implementing the homepage route \
with Flask and has it returning static HTML".

It is not a conflict when the user only wonders whether to do the thing, or talks \
about something else. Do not report the denial itself.

For each conflict give its source ("statement" or "message"), its number in that \
list, and one sentence in the third person stating what the user said there ("The \
user implemented a basic homepage route with Flask."). Return an empty list when \
nothing conflicts.
"""

SUMMARY_PROMPT = """\
You are keeping the outline of a long conversation between a user and an AI \
assistant. Between the <transcript> tags is one stretch of it. Do not continue the \
conversation and do not answer the user: describe what happened in it.

Write 3 or 4 bullet points, in the order things came up. Each bullet names one \
thing the user brought up, asked for or decided, in words the user would recognise, \
with the specifics attached to it (names, numbers, dates, versions, choices made). \
Add what the assistant advised only when it matters, in a few words.

One line per bullet, each starting with "- " and at most 25 words long. No heading \
and no closing remark.
"""

EXCHANGE_SUMMARY_PROMPT = """\
You are keeping the outline of a long conversation between a user and an AI \
assistant. Between the <transcript> tags is one stretch of it; each message is \
marked with its position (#n). Do not continue the conversation and do not answer \
the user: describe what happened in it.

Write one bullet point per exchange (a user message and the reply to it), in \
order. Each bullet starts with the position of the user's message, like \
"- #12: ...", and says two things: what the user brought up, asked for or decided, \
in words the user would recognise and with its specifics (names, numbers, dates, \
versions, choices made), and what the assistant gave in reply (the plan and its \
phases, the options compared, the advice, the fix), in a clause.

One line per bullet, at most 45 words. No heading and no closing remark.
"""
