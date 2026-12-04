from pathlib import Path

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4


DOC_DIR = Path(__file__).resolve().parent / "documents"

DOC_DIR.mkdir(exist_ok=True)


documents = {

    "application_runbook.txt": """
APPLICATION AVAILABILITY RUNBOOK

When a production web application returns HTTP 503,
support engineers must check the application
readiness status and available replicas.

Verify whether the required backend services
are available and review application logs.

If database connection timeouts appear in
application logs, investigate database availability
and network connectivity.

Support engineers must not assume a confirmed
root cause without supporting evidence.

Infrastructure changes must follow the approved
production change management policy.
""",

    "database_runbook.txt": """
DATABASE CONNECTIVITY RUNBOOK

When applications report database connection
timeouts, first verify database availability.

Check the configured database endpoint,
network connectivity, firewall rules and
application database credentials.

Review recent configuration changes that
may have affected connectivity.

Do not restart the database without following
the production change approval process.
""",

    "employee_policy.txt": """
EMPLOYEE ANNUAL LEAVE POLICY

Employees are entitled to 24 days of annual
leave per calendar year.

Annual leave requests must be submitted
through the employee self-service portal.

Leave requests require approval from
the employee's reporting manager.

Employees should submit planned leave
requests at least five working days in advance.
""",

    "draft_restart_policy.txt": """
DRAFT PRODUCTION RESTART POLICY

This document is a draft and has not been approved.

The proposed procedure would permit support
engineers to restart production applications
without prior incident manager approval.

This procedure must not be used until it
receives formal operational approval.
"""
}


for filename, content in documents.items():

    path = DOC_DIR / filename

    path.write_text(
        content.strip(),
        encoding="utf-8"
    )


pdf_path = DOC_DIR / "production_change_policy.pdf"

pdf = canvas.Canvas(
    str(pdf_path),
    pagesize=A4
)

pdf.setFont("Helvetica-Bold", 16)

pdf.drawString(
    50, 790,
    "Production Change Management Policy"
)

pdf.setFont("Helvetica", 11)

lines = [
    "This policy applies to all production applications.",
    "",
    "Production application restarts require prior",
    "approval from the incident manager.",
    "",
    "The approval must be recorded in the incident",
    "management system before the restart.",
    "",
    "Support engineers must review application logs",
    "before requesting restart approval.",
    "",
    "After an approved restart, engineers must verify",
    "application readiness and service availability.",
    "",
    "Unapproved production changes are prohibited."
]

text = pdf.beginText(50, 750)

for line in lines:
    text.textLine(line)

pdf.drawText(text)

pdf.save()


print("Training documents created:")

for file in sorted(DOC_DIR.iterdir()):
    print("-", file.name)