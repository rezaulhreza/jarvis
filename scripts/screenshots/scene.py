"""Write the demo project that the README screenshots show: a school team's field-trip planner.

    python scripts/screenshots/scene.py /Users/Shared/atlas-notes

The folder is made fresh each time. The date test fails on purpose: one of the screenshots shows the fix.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

FILES = {
    "README.md": """\
# Atlas Notes

Planning notes and small tools for the Year 10 geography field trip, 14 to 16 April 2027.

- `notes/` holds the minutes of each planning meeting.
- `budget.csv` is the trip budget. Amounts are in pounds.
- `atlas/` has helpers for trip dates and the budget. Run the tests with `python3 -m unittest`.
""",
    "notes/2026-10-02-kickoff.md": """\
# Kick-off, 2 October 2026

Present: Priya (trip lead), Tom, Aisha, Mr Okafor (finance)

- Trip dates agreed: arrive Wednesday 14 April 2027, leave Friday 16 April 2027. Two nights.
- 38 students and 4 staff so far.
- Total budget from the department is £6,800. Parents pay £120 each, the department covers the rest.
- Priya to call Moorside Bunkhouse about rooms and the classroom.
- Tom to get three coach quotes.
""",
    "notes/2026-10-16-venue-call.md": """\
# Call with Moorside Bunkhouse, 16 October 2026

Priya and Aisha. Spoke to the bookings manager.

- Rooms: £24 per person per night. 42 people for 2 nights is £2,016.
- Classroom with projector: £90 per day, both days. £180.
- They can do packed lunches for both field days at £6.50 per person per day. We said yes.
- Deposit is 25% of the room cost. Mr Okafor paid the deposit of £504 on 20 October.
- The balance is due 4 weeks before arrival.
- A refundable damage deposit of £150 is paid on arrival, by card.
""",
    "notes/2026-11-06-budget-review.md": """\
# Budget review, 6 November 2026

Present: Priya, Tom, Mr Okafor

- Two more students signed up and the school added a teaching assistant: now 40 students and 4 staff, 44 people.
- Priya told the bunkhouse. They confirmed the same rates for 44 people.
- Coach: the second quote (£1,450 return) is the best. Tom to book it next week.
- Still to do: put the packed lunches in the budget file, it is missing.
- Action for Aisha: check the date helper, the balance date it printed looked wrong.
""",
    "budget.csv": """\
item,supplier,amount_gbp,paid_gbp,due
Rooms (2 nights),Moorside Bunkhouse,2016.00,504.00,
Classroom (2 days),Moorside Bunkhouse,180.00,0.00,
Coach (return),Coach hire (quote 2),1450.00,0.00,2027-03-01
Field equipment,School stores,240.00,240.00,
First aid kits,School stores,60.00,0.00,2027-03-31
""",
    "atlas/__init__.py": "",
    "atlas/dates.py": '''\
"""Trip dates. The team writes dates the UK way: day, then month, then year."""
from datetime import date, datetime, timedelta


def parse_date(text: str) -> date:
    """Read a date such as '14/04/2027'."""
    return datetime.strptime(text.strip(), "%m/%d/%Y").date()


def nights(arrive: str, leave: str) -> int:
    """The number of nights between the day we arrive and the day we leave."""
    return (parse_date(leave) - parse_date(arrive)).days


def balance_due(arrive: str, weeks_before: int = 4) -> date:
    """The day the venue balance is due: a number of weeks before arrival."""
    return parse_date(arrive) - timedelta(weeks=weeks_before)
''',
    "atlas/budget.py": '''\
"""The trip budget in budget.csv."""
import csv
from pathlib import Path


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def outstanding(rows: list[dict[str, str]]) -> float:
    """What is still to pay, in pounds."""
    return sum(float(row["amount_gbp"]) - float(row["paid_gbp"] or 0) for row in rows)
''',
    "tests/__init__.py": "",
    "tests/test_dates.py": '''\
import unittest
from datetime import date

from atlas.dates import balance_due, nights, parse_date


class DatesTest(unittest.TestCase):
    def test_day_comes_first(self):
        self.assertEqual(parse_date("14/04/2027"), date(2027, 4, 14))

    def test_two_nights(self):
        self.assertEqual(nights("14/04/2027", "16/04/2027"), 2)

    def test_balance_is_due_four_weeks_before_arrival(self):
        self.assertEqual(balance_due("14/04/2027"), date(2027, 3, 17))


if __name__ == "__main__":
    unittest.main()
''',
    "tests/test_budget.py": '''\
import unittest

from atlas.budget import outstanding


class BudgetTest(unittest.TestCase):
    def test_outstanding_subtracts_what_is_paid(self):
        rows = [{"amount_gbp": "2016.00", "paid_gbp": "504.00"}, {"amount_gbp": "180.00", "paid_gbp": ""}]
        self.assertEqual(outstanding(rows), 1692.0)


if __name__ == "__main__":
    unittest.main()
''',
}


def write(target: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    for name, text in FILES.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    # A repository with one commit, so the interfaces show a branch. The user's git config is not read.
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "Trip team", "GIT_AUTHOR_EMAIL": "trips@example.org",
           "GIT_COMMITTER_NAME": "Trip team", "GIT_COMMITTER_EMAIL": "trips@example.org"}
    for command in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "Add the trip notes and budget"]):
        subprocess.run(["git", *command], cwd=target, env=env, check=True)


if __name__ == "__main__":
    write(Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/Shared/atlas-notes"))
