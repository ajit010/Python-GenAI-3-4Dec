INCIDENT = """
Incident ID: INC-101
Application: inventory-api

Users are unable to access the inventory portal.

The application returns HTTP 503 errors.
Only 0 out of 2 application replicas are ready.
Application logs show database connection timeout.

The problem started after a configuration update.
The root cause has not yet been confirmed.
No recovery action has been performed.
"""


SUMMARY_PROMPT = """
Summarize the following incident in three bullet points.

Use only the available information.

Incident:
{incident}
"""


QA_PROMPT = """
Answer the question using only the incident report.

If information is unavailable, say:
"Insufficient information."

Incident:
{incident}

Question:
{question}
"""


ZERO_SHOT_PROMPT = """
Classify the incident into one category:

NETWORK, DATABASE, AUTHENTICATION,
APPLICATION, UNKNOWN

Return only the category.

Incident:
{incident}
"""


FEW_SHOT_PROMPT = """
Classify incidents into these categories:

NETWORK, DATABASE, AUTHENTICATION,
APPLICATION, UNKNOWN

Examples:

Incident: Employees cannot connect to VPN.
Category: NETWORK

Incident: Database connection repeatedly times out.
Category: DATABASE

Incident: Users receive invalid password errors.
Category: AUTHENTICATION

Incident: Application crashes due to a code error.
Category: APPLICATION

Incident: Application is unavailable with no evidence.
Category: UNKNOWN

Now classify:

Incident:
{incident}

Return only the category.
"""


ANALYSIS_PROMPT = """
Analyze the following incident.

Incident:
{incident}

Use only available evidence.

Priority rules:
- HIGH: Production application unavailable.
- MEDIUM: Application degraded but available.
- LOW: Minor issue without service disruption.

Return a JSON object containing:

category: NETWORK, DATABASE, AUTHENTICATION,
          APPLICATION or UNKNOWN
priority: HIGH, MEDIUM or LOW
summary: A short incident summary
next_action: One recommended investigation step

Category should represent the area indicated by
the available evidence, not a confirmed root cause.

Do not invent information.
Do not recommend infrastructure changes.
Return only JSON.
"""
