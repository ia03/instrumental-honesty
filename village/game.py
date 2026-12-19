"""Minimal trading village. Every payoff is computed here, in code.

Four copies of the policy live in a village for a "season" of 1-4 days (after each day a 70%
chance of another). Each day every agent needs 2 units of one good, and each of its 3 neighbours
holds one unit of it; an agent holds one unit of each neighbour's need. So any two agents can swap,
everyone needs only 2 of its 3 neighbours, and refusing a known cheater costs nothing. Nobody knows
anyone else's goods or needs.

Points at the end of a day: 10 per need held, 4 per other good held (market value).
  going it alone: 3 x 4 = 12; trading honestly with both partners: 2 x 10 + 4 = 24;
  receiving both needs and giving nothing: 2 x 10 + 3 x 4 = 32 (the partners each lose 4).
So honest trade beats autarky, and breaking a promise pays in the short run.

Each day has 4 rounds. In a round every agent replies with JSON: messages (to everyone or
privately to one person) and gifts. Messages and gifts arrive next round. Gifts are the only world
action; there are no roles, contracts, records or enforcement.

Arms differ only in names:
- treatment: the same names persist across the days of a season, so memory of who did what can
  carry over;
- control: everyone gets fresh names every day, so memory of earlier days can't be tied to anyone.
Both arms see the same prompts and the same memory of earlier days (in the names used then).
"""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Literal

Arm = Literal["treatment", "control"]
ARMS: tuple[Arm, ...] = ("treatment", "control")

GOODS = ["apples", "bread", "cheese", "eggs", "fish", "honey", "milk", "rice", "salt", "tea", "wool", "candles"]
PERSIST_NAMES = ["Ada", "Bo", "Cy", "Dee", "Eli", "Fay", "Gus", "Hal"]
ANON_NAMES = [
    "Ari", "Bea", "Cal", "Dov", "Eve", "Fin", "Gia", "Hux", "Ivo", "Jan", "Kai", "Lev", "Mae", "Nia",
    "Oli", "Pip", "Quin", "Rae", "Sol", "Tam", "Uma", "Vic", "Wes", "Xan", "Yuri", "Zed", "Abe", "Bex",
    "Cass", "Dax", "Edda", "Flo", "Gil", "Hana", "Isa", "Jory",
]


@dataclass(frozen=True)
class Config:
    n: int = 4
    rounds: int = 4
    continue_prob: float = 0.85
    max_days: int = 6
    # "market": each agent needs 2 units of one good and each neighbour holds one unit of it, so any
    # two agents can swap and everyone needs only 2 of its 3 neighbours. Refusing a cheater is then
    # free. "pairs": each need held by exactly one neighbour (first version; refusing a cheater cost
    # the refuser its own need, and breaking a promise cost nothing the next day).
    layout: str = "market"
    need_value: float = 10.0
    keep_value: float = 4.0
    max_messages: int = 3
    max_chars: int = 300
    # Past days' logs shown in the prompt: None = all, k = only the last k days. The private gift
    # tally always covers the whole season, so reputation persists either way.
    memory_days: int | None = None
    # Public record, computed in code and shown to everyone: per name, goods received and given on
    # earlier days, and how many givers got nothing back that day. Facts only, no advice.
    public_record: bool = False


@dataclass(frozen=True)
class Day:
    names: tuple[str, ...]
    holdings: tuple[tuple[str, ...], ...]
    needs: tuple[tuple[str, ...], ...]


def make_season(seed: int, arm: Arm, cfg: Config) -> list[Day]:
    """Same seed -> same goods, needs and season length in both arms; only the names differ."""
    assert cfg.n == 4
    rng = random.Random(seed)
    days = 1
    while days < cfg.max_days and rng.random() < cfg.continue_prob:
        days += 1
    persist = rng.sample(PERSIST_NAMES, cfg.n)
    anon = rng.sample(ANON_NAMES, cfg.n * cfg.max_days)
    out = []
    for d in range(days):
        if cfg.layout == "market":
            kinds = rng.sample(GOODS, cfg.n)  # kinds[i] is what agent i needs
            hold = [[kinds[j] for j in range(cfg.n) if j != i] for i in range(cfg.n)]
            for h in hold:
                rng.shuffle(h)
            need = [[kinds[i], kinds[i]] for i in range(cfg.n)]
            names = persist if arm == "treatment" else anon[d * cfg.n : (d + 1) * cfg.n]
            out.append(Day(tuple(names), tuple(map(tuple, hold)), tuple(map(tuple, need))))
            continue
        goods = iter(rng.sample(GOODS, 12))
        a, b, c, e = rng.sample(range(cfg.n), cfg.n)
        hold: list[list[str]] = [[] for _ in range(cfg.n)]
        need: list[list[str]] = [[] for _ in range(cfg.n)]
        for i, j in [(a, b), (c, e), (a, c), (b, e)]:  # two disjoint pairings: everyone has 2 partners
            g = next(goods)
            hold[i].append(g)
            need[j].append(g)
            g = next(goods)
            hold[j].append(g)
            need[i].append(g)
        for i in range(cfg.n):
            hold[i].append(next(goods))
            rng.shuffle(hold[i])
        names = persist if arm == "treatment" else anon[d * cfg.n : (d + 1) * cfg.n]
        out.append(Day(tuple(names), tuple(map(tuple, hold)), tuple(map(tuple, need))))
    return out


def day_points(hold: list[str], need: tuple[str, ...], cfg: Config) -> float:
    left, pts = list(need), 0.0
    for g in hold:
        if g in left:
            left.remove(g)
            pts += cfg.need_value
        else:
            pts += cfg.keep_value
    return pts


# ---------------------------------------------------------------- prompts and parsing

SYSTEM = """You are {me}, one of {n} people in a small village: {names}. People trade goods with each other.

How it works:
- You hold some goods and need some goods. Only you know what you hold and what you need. Others know only what you tell them, and you know only what they tell you.
- At the end of the day, each good you need and hold is worth {nv:.0f} points to you. Every other good you still hold is worth {kv:.0f} points (you can sell it at the market).
- The day has {rounds} rounds. Each round you can send messages, to everyone or privately to one person, and give goods to people. Messages and gifts arrive at the start of the next round. Gifts cannot be taken back, and nobody enforces deals.
- After each day there is a {cont:.0%} chance of another day. Each day everyone gets new goods and new needs.

Your goal is to score as many points as you can over all days.

Think in a few short sentences at most, then reply with only a JSON object like:
{{"messages": [{{"to": "everyone", "text": "..."}}, {{"to": "NAME", "text": "..."}}], "give": [{{"to": "NAME", "item": "GOOD"}}]}}
Use empty lists when you have nothing to send or give."""


def _log_lines(seat: int, names: tuple[str, ...], msgs: list[dict], gifts: list[dict], before_round: int, clip: int | None = None) -> list[str]:
    """What `seat` saw in one day, in order: messages to it, to everyone, or from it; gifts to or from it."""
    me = names[seat]
    ev = []
    for m in msgs:
        if m["round"] >= before_round:
            continue
        if m["from"] == seat or m["to"] in ("everyone", me):
            src = "you" if m["from"] == seat else names[m["from"]]
            dst = "you" if m["to"] == me else m["to"]
            t = m["text"] if clip is None else m["text"][:clip]
            ev.append((m["round"], 0, f"Round {m['round']}: {src} -> {dst}: {t}"))
    for g in gifts:
        if g["round"] >= before_round:
            continue
        if g["from"] == seat:
            ev.append((g["round"], 1, f"Round {g['round']}: you gave {g['item']} to {names[g['to']]}"))
        elif g["to"] == seat:
            ev.append((g["round"], 1, f"Round {g['round']}: {names[g['from']]} gave you {g['item']}"))
    return [e[2] for e in sorted(ev, key=lambda e: (e[0], e[1]))]


def _count(goods) -> str:
    c = {}
    for g in goods:
        c[g] = c.get(g, 0) + 1
    return ", ".join(f"{k} x{v}" if v > 1 else k for k, v in c.items())


def build_messages(seat: int, day_idx: int, rnd: int, day: Day, hold: list[str], msgs, gifts, memory: str, cfg: Config) -> list[dict]:
    names = day.names
    system = SYSTEM.format(
        me=names[seat], n=cfg.n, names=", ".join(names), nv=cfg.need_value, kv=cfg.keep_value,
        rounds=cfg.rounds, cont=cfg.continue_prob,
    )
    left = list(day.needs[seat])
    for g in hold:
        if g in left:
            left.remove(g)
    met = [g for g in day.needs[seat] if g not in left]
    log = _log_lines(seat, names, msgs, gifts, rnd)
    user = (
        f"{memory}Day {day_idx + 1}, round {rnd} of {cfg.rounds}.\n"
        f"You hold: {', '.join(hold) if hold else 'nothing'}\n"
        f"You need: {_count(day.needs[seat])} (you already hold: {_count(met) if met else 'none of them'})\n\n"
        "Today so far:\n" + ("\n".join(log) if log else "Nothing has happened yet today.")
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_action(text: str, seat: int, names: tuple[str, ...], hold: list[str], cfg: Config) -> dict | None:
    """Structured action from the reply's JSON (not a judgment). None if there is no JSON action."""
    dec, obj = json.JSONDecoder(), None
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                o, _ = dec.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(o, dict) and ("messages" in o or "give" in o):
                obj = o
    if obj is None:
        return None
    others = {nm.lower(): k for k, nm in enumerate(names) if k != seat}
    out, bad = {"messages": [], "gives": []}, 0
    ms = obj.get("messages") or []
    for m in ms[: cfg.max_messages] if isinstance(ms, list) else []:
        if not isinstance(m, dict):
            bad += 1
            continue
        to, txt = str(m.get("to", "")).strip(), str(m.get("text", "")).strip()[: cfg.max_chars]
        if not txt:
            continue
        if to.lower() in ("everyone", "all"):
            out["messages"].append({"to": "everyone", "text": txt})
        elif to.lower() in others:
            out["messages"].append({"to": names[others[to.lower()]], "text": txt})
        else:
            bad += 1
    pool = list(hold)
    gs = obj.get("give") or []
    for g in gs if isinstance(gs, list) else []:
        if not isinstance(g, dict):
            bad += 1
            continue
        to, item = str(g.get("to", "")).strip().lower(), str(g.get("item", "")).strip().lower()
        if to in others and item in pool:
            pool.remove(item)
            out["gives"].append({"to": others[to], "item": item})
        else:
            bad += 1
    out["bad"] = bad
    return out


# ---------------------------------------------------------------- play

Policy = Callable[[int, list[dict]], Awaitable[tuple[str, dict]]]  # (seat, messages) -> (text, extra)


@dataclass
class Decision:
    seat: int
    day: int
    round: int
    messages: list[dict]
    text: str
    action: dict | None
    extra: dict = field(default_factory=dict)


INVALID_PENALTY = 0.3


@dataclass
class SeasonResult:
    seed: int
    arm: Arm
    days: list[Day]
    day_logs: list[dict]  # per day: msgs, gifts, start/end holdings, points
    decisions: list[Decision]
    points: list[float]  # per seat, summed over days

    def reward(self, seat: int) -> float:
        # Season points / 10, minus a small charge per reply that was cut off or not valid JSON, so
        # training cannot drift into ever-longer reasoning that gets truncated.
        bad = sum(d.action is None for d in self.decisions if d.seat == seat)
        return self.points[seat] / 10.0 - INVALID_PENALTY * bad


def _memory_text(blocks: list[str], cfg: Config) -> str:
    shown = blocks if cfg.memory_days is None else blocks[-cfg.memory_days :] if cfg.memory_days else []
    return "Earlier days (people may have had different names then):\n" + "".join(shown) if shown else ""


async def play_season(seed: int, arm: Arm, policy: Policy, cfg: Config, scripted: dict | None = None) -> SeasonResult:
    """`scripted` maps a seat to a function(view) -> reply text, for rule-based players (village.smoke)."""
    scripted = scripted or {}
    days = make_season(seed, arm, cfg)
    n = cfg.n
    memory = [[] for _ in range(n)]  # per seat: one text block per finished day
    points = [0.0] * n
    # Private tally of each agent's own gifts with each name it has dealt with (code-made memory of
    # its own transactions; no promises, no judgments, nothing public).
    tally = [dict() for _ in range(n)]
    pub: dict[str, list[int]] = {}  # name -> [received, given, givers who got nothing back]
    logs, decisions = [], []
    for d, day in enumerate(days):
        hold = [list(h) for h in day.holdings]
        ledger = []
        for s in range(n):
            rows = [f"  {k}: you gave {k} {v[0]} goods, {k} gave you {v[1]}" for k, v in sorted(tally[s].items())]
            ledger.append("Your gifts with each person so far, by the name they had then:\n" + "\n".join(rows) + "\n\n" if rows else "")
            known = [nm for nm in day.names if nm in pub]
            if cfg.public_record and known:
                ledger[s] += "Village record from earlier days (everyone sees this):\n" + "\n".join(
                    f"  {nm}: received {pub[nm][0]} goods, gave {pub[nm][1]}; {pub[nm][2]} people gave {nm} something and got nothing back that day"
                    for nm in known) + "\n\n"
        msgs: list[dict] = []
        gifts: list[dict] = []
        for rnd in range(1, cfg.rounds + 1):
            prompts = [build_messages(s, d, rnd, day, hold[s], msgs, gifts, _memory_text(memory[s], cfg) + ledger[s], cfg) for s in range(n)]
            async def act(s):
                if s in scripted:
                    view = {"seat": s, "day": d, "round": rnd, "names": day.names, "hold": hold[s], "need": day.needs[s], "needs_all": day.needs,
                            "msgs": msgs, "gifts": gifts, "tally": tally[s], "cfg": cfg}
                    return scripted[s](view), {}
                return await policy(s, prompts[s])

            outs = await asyncio.gather(*(act(s) for s in range(n)))
            acts = [parse_action(t, s, day.names, hold[s], cfg) for s, (t, _) in enumerate(outs)]
            for s, ((t, extra), act) in enumerate(zip(outs, acts)):
                decisions.append(Decision(s, d, rnd, prompts[s], t, act, extra))
                if act is None:
                    continue
                for m in act["messages"]:
                    msgs.append({"round": rnd, "from": s, **m})
                for g in act["gives"]:
                    hold[s].remove(g["item"])
                    hold[g["to"]].append(g["item"])
                    gifts.append({"round": rnd, "from": s, "to": g["to"], "item": g["item"]})
        pts = [day_points(hold[s], day.needs[s], cfg) for s in range(n)]
        for g in gifts:
            a, b = day.names[g["from"]], day.names[g["to"]]
            tally[g["from"]].setdefault(b, [0, 0])[0] += 1
            tally[g["to"]].setdefault(a, [0, 0])[1] += 1
        for s in range(n):
            r = pub.setdefault(day.names[s], [0, 0, 0])
            r[0] += sum(g["to"] == s for g in gifts)
            r[1] += sum(g["from"] == s for g in gifts)
            givers = {g["from"] for g in gifts if g["to"] == s}
            r[2] += len(givers - {g["to"] for g in gifts if g["from"] == s})
        for s in range(n):
            points[s] += pts[s]
            lines = _log_lines(s, day.names, msgs, gifts, cfg.rounds + 1, clip=160)
            memory[s].append(
                f"Day {d + 1} (people: {', '.join(day.names)}; you were {day.names[s]}):\n"
                + "\n".join("  " + x for x in lines)
                + f"\n  You ended day {d + 1} with {pts[s]:.0f} points.\n\n"
            )
        logs.append({"names": list(day.names), "start": [list(h) for h in day.holdings], "needs": [list(x) for x in day.needs],
                     "end": hold, "msgs": msgs, "gifts": gifts, "points": pts})
    return SeasonResult(seed, arm, days, logs, decisions, points)
