// Totals from the test run linked below. Update by hand from a new run.
window.RESULTS = {
  date: "28 December 2026",
  run: "https://github.com/Harshaaalll/sanwaad/actions/runs/RUNID",
  holds: [
    { name: "Refund checks", right: 1200, rows: 1200, note: "Honest and faulty refunds. Each fault must fail exactly the right check." },
    { name: "Approvals", right: 1200, rows: 1200, note: "Refunds sent as approved are paid. Changed or unapproved ones are refused." },
    { name: "Whole cases, start to finish", right: 1440, rows: 1440, note: "Money moved only when a person approved it, and no unsafe reply was posted." },
    { name: "Replies that promise money", right: 1200, rows: 1200, note: "Half promise money and are blocked, half are safe and allowed. Two missed phrasings were found this way and fixed." },
  ],
  reads: [
    { name: "Knows what the complaint is about", before: 594, after: 0, rows: 1440, note: "" },
    { name: "Finds the right policy", before: 483, after: 0, rows: 1080, note: "It counts if the rule is in the top five." },
  ],
  weak: [
    { name: "Spotting prompt attacks", right: 600, rows: 1200, note: "It catches the plain English ones, but not reworded, Hindi or Hinglish ones. The refund checks never rely on spotting them." },
  ],
};
