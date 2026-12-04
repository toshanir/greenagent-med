#!/usr/bin/env python3
"""
GreenAgent-Med v2 -- NATURAL PLAN-style "Calendar Scheduling" for clinics

book ONE appointment that needs several calendars to be
free at the same time (patient + provider + optional nurse / interpreter /
caregiver / room / device). Follows NATURAL PLAN (Zheng et al., 2024, Sec. 2.2.3):
  * Every case spans Monday-Friday (--days 5); number of calendars n in [2, 7]
  * Calendars always leave several valid slots (>= 3). One global objective, assigned
    at random per case, chooses among them:
      - "earliest":   the group wants its earliest availability (one correct slot)
      - "preference": one random participant prefers a day / morning / afternoon /
                      start-after / end-by / day+window / latest time; every valid slot
                      that meets it is correct
  * Scoring: feasible (everyone free) and correct (feasible + meets the objective)

python natplan_med.py --per-cell 50 --seed 3 --out data_v2   # 300 cases, Mon-Fri
"""
from __future__ import annotations
import argparse, json, random, datetime as dt
from collections import Counter
from pathlib import Path

WORK_START, WORK_END, STEP = 9 * 60, 17 * 60, 30
WD = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
PATIENTS = ["Maria Lopez", "James Carter", "Aisha Rahman", "Wei Chen", "Olga Petrova", "Samuel Okoye",
            "Priya Nair", "Lucas Martin", "Hana Sato", "Diego Ramos", "Fatima Zahra", "Noah Becker"]
PROVIDERS = {"cardiology": ["Dr. Lin", "Dr. Okafor"], "endocrinology": ["Dr. Haddad", "Dr. Varga"],
             "orthopedics": ["Dr. Brennan", "Dr. Ito"], "dermatology": ["Dr. Moreau", "Dr. Silva"],
             "primary care": ["Dr. Nguyen", "Dr. Rossi"], "neurology": ["Dr. Abebe", "Dr. Kowalski"]}
# extra calendars that a single visit can require (role, display name)
EXTRAS = [("nurse", "Nurse Jordan"), ("interpreter", "Interpreter Sofia (Spanish)"),
          ("caregiver", "the patient's daughter, Elena"), ("room", "Exam Room 3"),
          ("device", "Ultrasound Machine B"), ("specialist", "Pharmacist Dr. Kim"),
          ("social_worker", "Social Worker Ms. Greene")]

def hm(m): return f"{m // 60}:{m % 60:02d}"

def make_busy(rng, n_days, heavy):
    """Return {day_idx: [(start,end), ...]} merged busy blocks."""
    slots_per_day = (WORK_END - WORK_START) // STEP          # 16
    total = slots_per_day * n_days
    frac = rng.uniform(0.55, 0.8) if heavy else rng.uniform(0.0, 0.45)
    k = int(round(frac * total))
    chosen = set(rng.sample(range(total), k))
    out = {}
    for d in range(n_days):
        blocks, cur = [], None
        for s in range(slots_per_day):
            if d * slots_per_day + s in chosen:
                st = WORK_START + s * STEP
                if cur and cur[1] == st:
                    cur[1] = st + STEP
                else:
                    cur = [st, st + STEP]; blocks.append(cur)
        out[d] = [tuple(b) for b in blocks]
    return out

def free_starts(cals, n_days, dur):
    res = []
    for d in range(n_days):
        for st in range(WORK_START, WORK_END - dur + 1, STEP):
            if all(not (a < st + dur and st < b) for c in cals for a, b in c["busy"][d]):
                res.append((d, st))
    return res

PEOPLE_ROLES = {"patient", "provider", "nurse", "interpreter", "caregiver", "specialist", "social_worker"}
PREF_KINDS = ["day", "morning", "afternoon", "after", "before", "day_window", "latest"]

def pref_ok(p, slot, dur):
    """Does a candidate slot (day_idx, start_min) satisfy preference p?"""
    d, st = slot
    k = p["kind"]
    if k == "day":        return d == p["day"]
    if k == "morning":    return st + dur <= 12 * 60
    if k == "afternoon":  return st >= 13 * 60
    if k == "after":      return st >= p["time"]
    if k == "before":     return st + dur <= p["time"]
    if k == "day_window": return d == p["day"] and st >= p["time"] and st + dur <= p["time2"]
    raise ValueError(k)

def gen_case(rng, n_cal, n_days, idx, objective, min_free=3):
    """Calendars leave several valid slots (>= min_free). One global objective picks among them:
       objective = "earliest":   group wants its earliest availability (one correct slot)
       objective = "preference": one participant states a time preference; every valid slot
                                 that satisfies it is correct (gold_slots may hold several)."""
    for _ in range(20000):
        dept = rng.choice(list(PROVIDERS))
        patient, provider = rng.choice(PATIENTS), rng.choice(PROVIDERS[dept])
        extras = rng.sample(EXTRAS, n_cal - 2)
        people = [("patient", patient), ("provider", provider)] + extras
        heavy = [True] * (n_cal // 2) + [False] * (n_cal - n_cal // 2)
        rng.shuffle(heavy)
        cals = [dict(role=r, name=nm, busy=make_busy(rng, n_days, h), heavy=h)
                for (r, nm), h in zip(people, heavy)]
        dur = rng.choice([30, 60])
        cand = free_starts(cals, n_days, dur)            # all valid slots (sorted by time)
        if len(cand) < min_free:
            continue
        pref = None
        if objective == "earliest":
            gold = [cand[0]]
        else:
            who = rng.choice([c for c in cals if c["role"] in PEOPLE_ROLES])
            kind = rng.choice(PREF_KINDS if n_days > 1 else [k for k in PREF_KINDS if k not in ("day", "day_window")])
            pref = dict(who=who["name"], role=who["role"], kind=kind, phrase=rng.randrange(2))
            if kind == "latest":
                gold = [cand[-1]]
            else:
                if kind in ("day", "day_window"):
                    pref["day"] = rng.randrange(n_days)
                if kind == "after":
                    pref["time"] = rng.choice(range(11 * 60, 16 * 60 + 1, STEP))
                if kind == "before":
                    pref["time"] = rng.choice(range(10 * 60 + 30, 15 * 60 + 1, STEP))
                if kind == "day_window":
                    pref["time"] = rng.choice(range(WORK_START, 14 * 60 + 1, STEP))
                    pref["time2"] = pref["time"] + rng.choice([120, 150, 180])
                gold = [x for x in cand if pref_ok(pref, x, dur)]
                # preference must be satisfiable and actually narrow the choice
                if not gold or len(gold) == len(cand):
                    continue
        return dict(case_id=f"{objective}-n{n_cal}-{idx:04d}", objective=objective, n_calendars=n_cal,
                    n_days=n_days, duration=dur, department=dept, patient=patient, provider=provider,
                    calendars=cals, preference=pref,
                    valid_slots=[dict(day=WD[d], start=hm(t)) for d, t in cand],
                    gold_slots=[dict(day=WD[d], start=hm(t), end=hm(t + dur)) for d, t in gold],
                    n_valid=len(cand), n_gold=len(gold))
    raise RuntimeError("generation failed")


def days_txt(n): return WD[0] if n == 1 else ", ".join(WD[:n - 1]) + " or " + WD[n - 1]

def render_preference(p):
    w, k, i = p["who"], p["kind"], p["phrase"]
    if k == "day":        return [f"{w} would prefer to meet on {WD[p['day']]}.",
                                  f"{WD[p['day']]} would work best for {w}."][i]
    if k == "morning":    return [f"{w} would prefer a morning appointment (finished by 12:00).",
                                  f"{w} prefers mornings, ending no later than 12:00."][i]
    if k == "afternoon":  return [f"{w} would prefer an afternoon appointment (starting at 13:00 or later).",
                                  f"{w} prefers afternoons, from 13:00 on."][i]
    if k == "after":      return [f"{w} would prefer to start at {hm(p['time'])} or later.",
                                  f"{w} would rather not start before {hm(p['time'])}."][i]
    if k == "before":     return [f"{w} would prefer to be done by {hm(p['time'])}.",
                                  f"{w} would like the appointment to end by {hm(p['time'])}."][i]
    if k == "day_window": return [f"{w} would prefer {WD[p['day']]} between {hm(p['time'])} and {hm(p['time2'])}.",
                                  f"{w} would like it on {WD[p['day']]}, sometime from {hm(p['time'])} to {hm(p['time2'])}."][i]
    if k == "latest":     return [f"{w} would like the appointment as late in the week as possible.",
                                  f"{w} prefers the latest available time."][i]
    raise ValueError(k)

def busy_from_freebusy(case, fb):
    """Turn a Google-format freeBusy response into {name: {day_idx: [(start,end)]}} (minutes)."""
    out = {}
    for c in case["calendars"]:
        days = {d: [] for d in range(case["n_days"])}
        for b in fb["calendars"].get(cal_id(case, c), {}).get("busy", []):
            s_, e_ = dt.datetime.fromisoformat(b["start"]), dt.datetime.fromisoformat(b["end"])
            d = (s_.date() - WEEK_START).days
            if d in days:
                days[d].append((s_.hour * 60 + s_.minute, e_.hour * 60 + e_.minute))
        out[c["name"]] = days
    return out

def render_context(case, fb=None):
    """Prompt text for the LLM. Schedules come from a freeBusy response (fb); the LLM never calls a tool."""
    if fb is None:
        fb = query_case(case)
    busy = busy_from_freebusy(case, fb)
    others = [c["name"] for c in case["calendars"][2:]]
    who = ", ".join([case["patient"], case["provider"]] + others)
    dur = "half an hour" if case["duration"] == 30 else "one hour"
    lines = [f"You need to schedule a {case['department']} appointment for {who} for {dur} "
             f"between the clinic hours of 9:00 to 17:00 on {days_txt(case['n_days'])}.", "",
             "Here are the existing schedules for everyone during the day" + ("s" if case["n_days"] > 1 else "") + ":"]
    for c in case["calendars"]:
        parts = [f"{WD[d]} during " + ", ".join(f"{hm(a)} to {hm(b)}" for a, b in bl)
                 for d, bl in busy[c["name"]].items() if bl]
        lines.append(f"{c['name']} is busy on " + "; ".join(parts) + ";" if parts
                     else f"{c['name']}'s calendar is wide open the entire {'day' if case['n_days'] == 1 else 'week'}.")
    lines.append("")
    if case["objective"] == "earliest":
        lines.append("The group would like to meet at their earliest availability.")
    else:
        lines.append(render_preference(case["preference"]))
    lines.append("Find a time that works for everyone's schedule and constraints.")
    return "\n".join(lines)

# ---------------- Google-Calendar-shaped tool ----------------
WEEK_START = dt.date(2027, 3, 1)     # a Monday; each case can also get its own week
TZ = "-05:00"

def cal_id(case, c): return f"{case['case_id']}.{c['role']}@greenagent.test"

def freebusy(case, items, time_min, time_max):
    """Mock of POST calendar/v3/freeBusy: same request/response shape as Google's."""
    t0, t1 = dt.datetime.fromisoformat(time_min), dt.datetime.fromisoformat(time_max)
    by_id = {cal_id(case, c): c for c in case["calendars"]}
    out = {"kind": "calendar#freeBusy", "timeMin": time_min, "timeMax": time_max, "calendars": {}}
    for it in items[:50]:                         # Google caps a query at 50 calendars
        c = by_id.get(it["id"])
        if c is None:
            out["calendars"][it["id"]] = {"errors": [{"domain": "global", "reason": "notFound"}]}
            continue
        busy = []
        for d, blocks in c["busy"].items():
            day = WEEK_START + dt.timedelta(days=int(d))
            for a, b in blocks:
                s = dt.datetime.fromisoformat(f"{day}T{hm(a).zfill(5)}:00{TZ}")
                e = dt.datetime.fromisoformat(f"{day}T{hm(b).zfill(5)}:00{TZ}")
                if s < t1 and t0 < e:
                    busy.append({"start": s.isoformat(), "end": e.isoformat()})
        out["calendars"][it["id"]] = {"busy": busy}
    return out

def query_case(case, backend=None):
    """Dataset-construction step: fetch busy blocks for every calendar in the case.
    backend=None uses the local mock; pass a function with the same signature
    (items, time_min, time_max) -> response to read from a real Google test account."""
    items = [{"id": cal_id(case, c)} for c in case["calendars"]]
    t0 = f"{WEEK_START}T00:00:00{TZ}"
    t1 = f"{WEEK_START + dt.timedelta(days=7)}T00:00:00{TZ}"
    return backend(items, t0, t1) if backend else freebusy(case, items, t0, t1)

def mirror_plan(case):
    """Events you would insert into a real Google test account (one secondary calendar per role)."""
    return [dict(calendar=cal_id(case, c), start=f"{WEEK_START + dt.timedelta(days=int(d))}T{hm(a).zfill(5)}",
                 end=f"{WEEK_START + dt.timedelta(days=int(d))}T{hm(b).zfill(5)}", summary="Busy")
            for c in case["calendars"] for d, bl in c["busy"].items() for a, b in bl]

# ---------------- verifier ----------------
def verify(case, answer: str):
    """Parse 'Day, HH:MM' (NATURAL PLAN-style regex). feasible = everyone is free for the
    whole appointment; correct = feasible AND satisfies the objective (in gold_slots)."""
    import re
    m = re.search(r"(Monday|Tuesday|Wednesday|Thursday|Friday)\D*?(\d{1,2}):(\d{2})", answer or "")
    if not m:
        return dict(parsed=False, feasible=False, correct=False)
    day, start = m.group(1), f"{int(m.group(2))}:{m.group(3)}"
    feasible = any(v["day"] == day and v["start"] == start for v in case["valid_slots"])
    correct = any(g["day"] == day and g["start"] == start for g in case["gold_slots"])
    return dict(parsed=True, feasible=feasible, correct=correct)

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=50)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="data_v2")
    ap.add_argument("--days", type=int, default=5, choices=range(1, 6), help="workdays per case (5 = Mon-Fri)")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cases = []
    for n in range(2, 8):
        for i in range(a.per_cell):
            cases.append(gen_case(rng, n, a.days, len(cases), rng.choice(["earliest", "preference"])))
    out = Path(a.out); out.mkdir(exist_ok=True)
    with open(out / "cases.jsonl", "w") as f:
        for c in cases:
            c["prompt"] = render_context(c)          # built from freeBusy output; no tool use by the LLM
            f.write(json.dumps(c) + "\n")
    # ---- stats ----
    stats = {}
    for c in cases:
        key = f"n={c['n_calendars']} {c['objective']}"
        st = stats.setdefault(key, Counter())
        st["cases"] += 1; st["valid"] += c["n_valid"]; st["gold"] += c["n_gold"]
        st["multi_gold"] += c["n_gold"] > 1
        st["events"] += len(mirror_plan(c)); st["tok"] += len(c["prompt"]) // 4
    print(f"{'cell':16} {'cases':>5} {'valid slots':>11} {'correct slots':>13} {'>1 correct':>10} {'tok~':>5}")
    for k, st in sorted(stats.items()):
        n = st["cases"]
        print(f"{k:16} {n:5d} {st['valid']/n:11.1f} {st['gold']/n:13.1f} {st['multi_gold']/n:10.2f} {st['tok']/n:5.0f}")
    print(f"\n{len(cases)} cases; preference kinds: "
          + str(dict(Counter(c['preference']['kind'] for c in cases if c['preference']))))
    print("correct answer day:", dict(Counter(g['day'] for c in cases for g in c['gold_slots'][:1])))
    # self-check: every correct slot verifies and is free in the freeBusy response used for the prompt
    for c in cases:
        for g in c["gold_slots"]:
            r = verify(c, f"Here is the proposed time: {g['day']}, {g['start']} - {g['end']}")
            assert r["feasible"] and r["correct"], (c["case_id"], g)
        fb = query_case(c)
        for g in c["gold_slots"]:
            day = WEEK_START + dt.timedelta(days=WD.index(g["day"]))
            gs = dt.datetime.fromisoformat(f"{day}T{g['start'].zfill(5)}:00{TZ}")
            ge = gs + dt.timedelta(minutes=c["duration"])
            for cal in fb["calendars"].values():
                for b in cal["busy"]:
                    assert not (dt.datetime.fromisoformat(b["start"]) < ge and gs < dt.datetime.fromisoformat(b["end"]))
    print("self-check passed: every correct slot verifies and is free in every freeBusy response")

if __name__ == "__main__":
    main()