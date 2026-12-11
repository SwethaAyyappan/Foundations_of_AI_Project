"""
app.py - Play Leduc Hold'em against the adaptive AI.

Run from the project root:  streamlit run ui/app.py
"""
import os
import sys

import pandas as pd
import streamlit as st

# Streamlit runs this file as a script, so make the project's packages importable.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from decision_policy.decision_policy import RAISE_AMOUNT  # noqa: E402
from ui.bayes import svg_beta_curves, svg_posterior_history  # noqa: E402
from ui.game import HUMAN, Match, card_label  # noqa: E402

st.set_page_config(page_title="Leduc Hold'em vs the adaptive AI", page_icon="🃏", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------- styling ----------------
st.markdown("""
<style>
html { font-size: 17px; }
.block-container { padding-top: 3.2rem; padding-bottom: 1rem; max-width: 1500px; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
h1 { font-size: 1.7rem !important; padding: 0 !important; margin: 0 !important; }

.stats { display: flex; gap: .6rem; justify-content: flex-end; flex-wrap: wrap; }
.stat { background: #1d2229; border: 1px solid #2c333c; border-radius: 10px; padding: .35rem .8rem;
        text-align: center; min-width: 92px; }
.stat .k { font-size: .75rem; opacity: .7; text-transform: uppercase; letter-spacing: .04em; }
.stat .v { font-size: 1.25rem; font-weight: 700; }
.pos { color: #4cc38a; } .neg { color: #ff6b6b; }

.felt { background: radial-gradient(ellipse at center, #1c7a4a 0%, #105a35 70%, #0c4a2b 100%);
        border: 6px solid #3b2a1a; border-radius: 120px; padding: 1.4rem 2.5rem 1.1rem;
        color: #f4f4f4; box-shadow: inset 0 0 30px rgba(0,0,0,.45); }
.seats { display: flex; justify-content: space-between; align-items: center; gap: 1rem; }
.seat, .middle { text-align: center; flex: 1; }
.who { font-size: 1.05rem; font-weight: 700; margin-bottom: .35rem; }
.bet { display: inline-block; background: rgba(0,0,0,.35); border-radius: 999px; padding: .05rem .6rem;
       font-size: .9rem; font-weight: 600; margin-left: .3rem; }
.pot { font-size: 1.5rem; font-weight: 800; margin-bottom: .35rem; }
.sub { font-size: .85rem; opacity: .8; margin-top: .25rem; }
.status { text-align: center; margin-top: 1rem; font-size: 1.1rem; font-weight: 600;
          background: rgba(0,0,0,.3); border-radius: 999px; padding: .4rem 1rem; }

.card { display: inline-block; width: 82px; height: 116px; border-radius: 10px; background: #fff;
        border: 2px solid #222; color: #111; font-size: 2.1rem; font-weight: 800; line-height: 112px;
        text-align: center; box-shadow: 3px 4px 10px rgba(0,0,0,.4); }
.card.red { color: #d12d2d; }
.card.back { background: repeating-linear-gradient(45deg, #24508a, #24508a 8px, #2f66ad 8px, #2f66ad 16px);
             border-color: #173b5c; }
.card.empty { background: rgba(255,255,255,.05); border: 2px dashed rgba(255,255,255,.45); box-shadow: none; }

.log { font-size: .95rem; margin: .6rem 0 .5rem; opacity: .9; }
.log .step { display: inline-block; background: #1d2229; border: 1px solid #2c333c; border-radius: 6px;
             padding: .05rem .45rem; margin: .1rem .15rem; }
.log .ai { border-color: #3d5a80; } .log .div { opacity: .6; border-style: dashed; }

div.stButton > button { font-size: 1.05rem; font-weight: 600; padding: .55rem 0; }

.dec { background: #1d2229; border: 1px solid #2c333c; border-radius: 10px; padding: .6rem .8rem;
       margin-bottom: .55rem; }
.dec .head { font-size: 1rem; margin-bottom: .35rem; }
.pill { display: inline-block; background: #2a3440; border-radius: 999px; padding: .05rem .55rem;
        font-size: .85rem; margin-left: .35rem; }
.ev { display: inline-block; border: 1px solid #39424d; border-radius: 6px; padding: .1rem .5rem;
      margin: .1rem .25rem .1rem 0; font-size: .92rem; }
.ev.best { background: #1f4d36; border-color: #4cc38a; font-weight: 700; }

.read { width: 100%; border-collapse: collapse; font-size: .92rem; }
.read th { text-align: center; font-weight: 600; opacity: .75; padding: .25rem; font-size: .8rem;
           text-transform: uppercase; letter-spacing: .03em; }
.read th:first-child, .read td:first-child { text-align: left; }
.read td { padding: .35rem .4rem; text-align: center; border-top: 1px solid #2c333c; }
.bar { height: 10px; background: #2a3038; border-radius: 6px; overflow: hidden; margin: .3rem 0 .2rem; }
.bar > div { height: 100%; background: linear-gradient(90deg, #e0a03a, #4cc38a); }
.muted { opacity: .7; font-size: .88rem; }
.subtitle { font-size: .95rem; opacity: .75; margin-top: .15rem; }

.explain { background: #1a2027; border-left: 3px solid #5aa9e6; border-radius: 6px; padding: .55rem .8rem;
           font-size: .93rem; line-height: 1.45; }
.formula { font-size: .9rem; background: #1a2027;
           border-radius: 6px; padding: .45rem .7rem; margin: .5rem 0 .2rem; }
.upd { font-size: .95rem; padding: .3rem 0; border-bottom: 1px solid #2c333c; }
.upd.warn { color: #f0c36d; border-bottom: none; }
.tag { display: inline-block; border: 1px solid #5aa9e6; border-radius: 6px; padding: 0 .4rem; font-size: .8rem;
       margin-right: .3rem; }
.read.bayes td { padding: .3rem .35rem; }
.track { position: relative; height: 10px; background: #2a3038; border-radius: 6px; flex: 1; }
.track .band { position: absolute; top: 0; height: 100%; border-radius: 6px; }
.track .dot { position: absolute; top: -3px; width: 4px; height: 16px; border-radius: 2px; transform: translateX(-2px); }
.track .fill { height: 100%; background: #5aa9e6; border-radius: 6px; }
.track .tick { position: absolute; top: -4px; width: 2px; height: 18px; background: #e9ecef; opacity: .75; }
.rk { display: flex; align-items: center; gap: .5rem; font-size: .9rem; margin: .2rem 0; }
.rk .lbl { width: 1rem; font-weight: 800; }
.rk .val { width: 8.5rem; text-align: right; }
.rk .iv { width: 4.2rem; text-align: right; font-size: .78rem; opacity: .75; }
</style>
""", unsafe_allow_html=True)

ACTION_WORDS = {"fold": "folds", "check": "checks", "call": "calls", "raise": "raises"}


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def card_html(card, hidden=False):
    if hidden:
        return '<span class="card back"></span>'
    if not card:
        return '<span class="card empty"></span>'
    red = " red" if card[0] == "H" else ""
    return f'<span class="card{red}">{card_label(card)}</span>'


def describe_actions(actions):
    """[('You', 'raise'), ('AI', 'calls'), (None, 'public card'), ...] for one hand."""
    steps, rnd, counter = [], 0, 0
    for pid, action in actions:
        steps.append(("You", action) if pid == HUMAN else ("AI", ACTION_WORDS[action]))
        if action == "raise":
            counter = 1
        elif action != "fold":
            counter += 1
            if counter >= 2 and rnd == 0:
                steps.append((None, "public card"))
                rnd, counter = 1, 0
    return steps


def signed(x, digits=0):
    cls = "pos" if x > 0 else "neg" if x < 0 else ""
    return f'<span class="{cls}">{x:+.{digits}f}</span>'


# ---------------- state ----------------
if "match" not in st.session_state:
    st.session_state.match = Match()
    st.session_state.match.new_hand()
st.session_state.setdefault("live", False)
st.session_state.setdefault("peek", False)
match: Match = st.session_state.match
live, peek = st.session_state.live, st.session_state.peek


def new_match():
    st.session_state.match = Match()
    st.session_state.match.new_hand()


def play(action):
    st.session_state.match.act(action)


def deal():
    st.session_state.match.new_hand()


# ---------------- top bar ----------------
total, running = match.score()
hands = len(match.history)
title_col, stats_col, menu_col = st.columns([5, 4, 2], vertical_alignment="center")
with title_col:
    st.title("🃏 Can you beat an AI that learns you?")
    html('<div class="subtitle">A Bayesian opponent model updates its beliefs about you after every action. '
         'Watch it happen in the 📊 tab.</div>')
with stats_col:
    html(f"""<div class="stats">
<div class="stat"><div class="k">Hands</div><div class="v">{hands}</div></div>
<div class="stat"><div class="k">Your chips</div><div class="v">{signed(total)}</div></div>
<div class="stat"><div class="k">Per hand</div><div class="v">{signed(total / hands if hands else 0, 2)}</div></div>
</div>""")
with menu_col:
    c1, c2 = st.columns(2)
    with c1.popover("⚙️", help="Settings", width="stretch"):
        st.toggle("Show the AI's reasoning during the hand", key="live",
                  help="Off: you see why it played as it did once the hand is over. "
                       "On: straight away (good for demos, but it hints at its card).")
        st.toggle("Peek at the AI's card", key="peek")
        st.button("New match (wipe the AI's memory of you)", on_click=new_match, width="stretch")
    with c2.popover("📖", help="Rules", width="stretch"):
        st.markdown("""
**Leduc Hold'em**
- Deck: J, Q, K in two suits (6 cards). You each get one card.
- Blinds 1 and 2. Bets are 2 chips before the public card, 4 after.
- At most 2 raises per round.
- At showdown, pairing the public card wins; otherwise the higher card wins.

**How the AI learns (Bayesian modelling)**
- *Your actions:* in each situation it keeps a Dirichlet posterior over fold / check-call / raise,
  starting from one imaginary observation each (the prior) and adding every action you take.
- *Your raises:* at showdowns it sees your card and updates Beta posteriors for how often you
  raise strong and weak hands. The gap between them is how much it trusts your raises.
- *Your card:* during a hand it starts from equal odds over the cards it can't see and reweights
  them with Bayes' rule after each of your actions, using the two models above.
""")

left, right = st.columns([11, 9], gap="large")

# ---------------- table ----------------
with left:
    t = match.table()
    last = match.history[-1] if match.hand_over and match.history else None
    show_ai = peek or (last is not None and last.showdown)

    if match.your_turn():
        cost = t["ai_bet"] - t["your_bet"]
        status = f"Your turn · {cost} to call" if cost else "Your turn"
    elif last is not None:
        if last.human_chips > 0:
            status = f'You won <span class="pos">{last.human_chips:.0f}</span> chips'
        elif last.human_chips < 0:
            status = f'You lost <span class="neg">{-last.human_chips:.0f}</span> chips'
        else:
            status = "Split pot"
        if last.showdown:
            status += (f" · your {card_label(last.human_card)} vs the AI's {card_label(last.ai_card)}")
        else:
            status += " · " + ("you folded" if last.actions[-1][0] == HUMAN else "the AI folded")
    else:
        status = ""

    html(f"""<div class="felt"><div class="seats">
<div class="seat"><div class="who">You <span class="bet">bet {t['your_bet']}</span></div>{card_html(t['your_card'])}</div>
<div class="middle"><div class="pot">Pot {t['pot']}</div>{card_html(t['public_card'])}<div class="sub">public card</div></div>
<div class="seat"><div class="who">AI <span class="bet">bet {t['ai_bet']}</span></div>{card_html(t['ai_card'], hidden=not show_ai)}</div>
</div><div class="status">{status}</div></div>""")

    steps = describe_actions(t["actions"])
    chips = "".join(
        f'<span class="step div">{text}</span>' if who is None else
        f'<span class="step{" ai" if who == "AI" else ""}">{who} {text}</span>' for who, text in steps)
    html(f'<div class="log"><b>This hand:</b> {chips or "<span class=muted>no bets yet</span>"}</div>')

    if match.your_turn():
        rnd = 0 if t["public_card"] is None else 1
        cost = t["ai_bet"] - t["your_bet"]
        labels = {"fold": "Fold", "check": "Check", "call": f"Call {cost}",
                  "raise": f"Raise to {t['ai_bet'] + RAISE_AMOUNT[rnd]}"}
        legal = match.legal_actions()
        order = [a for a in ("fold", "check", "call", "raise") if a in legal]
        if "check" in order and "fold" in order:
            order.remove("fold")          # folding when you can check for free is never useful
        for col, action in zip(st.columns(len(order)), order):
            col.button(labels[action], key=f"act_{action}", on_click=play, args=(action,), width="stretch",
                       type="primary" if action == "raise" else "secondary")
    else:
        st.button("Deal next hand", on_click=deal, type="primary", width="stretch")

# ---------------- AI panels ----------------
COLORS = {"fold": "#e0475b", "passive": "#5aa9e6", "raise": "#e0a03a", "strong": "#4cc38a", "weak": "#e0475b"}
SHORT = {(0, True): "R1 · facing bet", (0, False): "R1 · no bet", (1, True): "R2 · facing bet",
         (1, False): "R2 · no bet"}
LEVEL = {0: "weak", 1: "medium", 2: "strong"}


def pct(x):
    return f"{x:.0%}"


def interval_bar(mean, lo, hi, color):
    """A 0-100% track with the credible interval shaded and the posterior mean marked."""
    return (f'<div class="track"><div class="band" style="left:{lo * 100:.1f}%;width:{(hi - lo) * 100:.1f}%;'
            f'background:{color}55"></div><div class="dot" style="left:{mean * 100:.1f}%;background:{color}">'
            f'</div></div>')


def belief_rows(prior, post):
    rows = []
    for rank in ("J", "Q", "K"):
        p, q = prior[rank], post[rank]
        arrow = "" if abs(q - p) < 0.005 else (f' <span class="pos">▲</span>' if q > p else ' <span class="neg">▼</span>')
        rows.append(f'<div class="rk"><span class="lbl">{rank}</span><div class="track">'
                    f'<div class="fill" style="width:{q * 100:.1f}%"></div>'
                    f'<div class="tick" style="left:{p * 100:.1f}%"></div></div>'
                    f'<span class="val">{pct(q)}{arrow} <span class="muted">was {pct(p)}</span></span></div>')
    return "".join(rows)


with right:
    bayes_tab, thinking_tab, history_tab = st.tabs(["📊 Bayesian model", "🧠 AI's decisions", "📈 Match"])

    # ---- the Bayesian model of you ----
    with bayes_tab:
        view = st.segmented_control("View", ["Latest update", "Your actions", "Your raises"],
                                    default="Latest update", key="bayes_view",
                                    label_visibility="collapsed") or "Latest update"

        if view == "Latest update":
            done = match.history[-1] if match.history else None
            if done is None:
                html("""<div class="explain"><b>Prior → evidence → posterior.</b> The AI starts with a
<b>prior</b>: before seeing you play it assumes fold, check/call and raise are equally likely (one
imaginary observation each). Every action you take is <b>evidence</b> that updates its belief into a
<b>posterior</b>, which its search then uses to predict you. Play a hand to see the first update.</div>""")
            else:
                html(f"<p><b>What the AI learned from hand {done.number}</b></p>")
                lines = []
                for u in done.updates:
                    key = "passive" if u["action"] in ("check", "call") else u["action"]
                    d = u["after"] - u["before"]
                    lines.append(f'<div class="upd"><span class="tag" style="border-color:{COLORS[key]}">'
                                 f'{SHORT[u["context"]]}</span> you <b>{u["action"]}</b> → '
                                 f'P({u["action"]}) {pct(u["before"])} → <b>{pct(u["after"])}</b> '
                                 f'<span class="muted">({d * 100:+.1f} pts)</span></div>')
                html("".join(lines) or '<p class="muted">You had no decision to make this hand.</p>')
                for ctx in done.resets:
                    html(f'<div class="upd warn">⚡ Change detected in <b>{SHORT[ctx]}</b>: your recent '
                         "actions no longer match its long-term estimate, so it reset that situation to "
                         "your recent play.</div>")
                hb, ha = done.honesty_before, done.honesty_after
                if done.showdown:
                    ev_lines = []
                    for e in done.evidence:
                        used = e["level"] != 1
                        ev_lines.append(
                            f'<li>Round {e["round"] + 1}: your card was <b>{LEVEL[e["level"]]}</b> and you '
                            f'<b>{"raised" if e["raised"] else "did not raise"}</b>'
                            + ("" if used else ' <span class="muted">(medium hands are not counted)</span>')
                            + "</li>")
                    html(f"""<div class="explain" style="margin-top:.6rem"><b>Showdown: it saw your
{card_label(done.human_card)}</b>, so it could check what your bets meant.
<ul style="margin:.3rem 0">{''.join(ev_lines) or '<li>You made no decision where raising was possible.</li>'}</ul>
P(raise | strong) {pct(hb['strong']['mean'])} → <b>{pct(ha['strong']['mean'])}</b> ·
P(raise | weak) {pct(hb['weak']['mean'])} → <b>{pct(ha['weak']['mean'])}</b><br>
Trust in your raises {pct(hb['trust'])} → <b>{pct(ha['trust'])}</b></div>""")
                else:
                    html('<div class="explain" style="margin-top:.6rem">No showdown, so your card stayed '
                         "hidden: the raise model (trust) did not change this hand.</div>")

        elif view == "Your actions":
            used = [u["context"] for h in match.history[-1:] for u in h.updates]
            default_ctx = SHORT[used[-1]] if used else SHORT[(0, True)]
            picked = st.segmented_control("Situation", list(SHORT.values()), default=default_ctx,
                                          key="bayes_ctx", label_visibility="collapsed") or default_ctx
            ctx = next(c for c, s in SHORT.items() if s == picked)
            post = match.timeline[-1]["contexts"][ctx]
            total = sum(v["count"] for v in post.values())
            k, alpha = len(post), next(iter(post.values()))["prior"]
            rows = "".join(
                f'<tr><td><b style="color:{COLORS[key]}">{v["action"]}</b></td><td>{alpha:g}</td>'
                f'<td>{v["count"]:.0f}</td><td><b>{pct(v["mean"])}</b></td>'
                f'<td style="width:46%"><div class="rk">{interval_bar(v["mean"], v["lo"], v["hi"], COLORS[key])}'
                f'<span class="iv">{v["lo"] * 100:.0f}–{v["hi"] * 100:.0f}%</span></div></td></tr>'
                for key, v in ((key, post[key]) for key in ("fold", "passive", "raise") if key in post))
            raise_v = post["raise"]
            html(f"""<table class="read bayes"><tr><th>Action</th><th>Prior</th><th>Seen</th>
<th>Posterior</th><th>90% credible interval</th></tr>{rows}</table>
<div class="formula">P(raise) = (seen + prior) / (total + {k} × prior) = ({raise_v['count']:.0f} + {alpha:g}) /
({total:.0f} + {k * alpha:g}) = <b>{pct(raise_v['mean'])}</b></div>""")
            if len(match.timeline) > 1:
                series = []
                for key, v in post.items():
                    hist = [snap["contexts"][ctx][key] for snap in match.timeline]
                    series.append((v["action"], COLORS[key], [h["mean"] for h in hist],
                                   [h["lo"] for h in hist], [h["hi"] for h in hist]))
                legend = " ".join(f'<span style="color:{c}">■</span> {lbl}' for lbl, c, *_ in series)
                html(f'<div class="muted" style="margin:.5rem 0 .2rem">Posterior after each hand '
                     f'(0 = prior) · band = 90% interval, narrowing as the AI grows more certain · {legend}</div>'
                     + svg_posterior_history(series))

        else:   # Your raises
            hon = match.timeline[-1]["honesty"]
            s, w = hon["strong"], hon["weak"]
            html(f"""<div class="explain">When a hand reaches showdown the AI sees your card, so it learns two
probabilities, each with a <b>Beta</b> posterior: how often you raise with a <b style="color:{COLORS['strong']}">strong</b>
hand and how often with a <b style="color:{COLORS['weak']}">weak</b> one. The further apart they are, the more a raise
from you really signals strength.</div>
<div class="formula">trust = (P(raise | strong) − P(raise | weak)) / P(raise | strong) =
({s['mean']:.2f} − {w['mean']:.2f}) / {s['mean']:.2f} = <b>{pct(hon['trust'])}</b>
<span class="muted">(clipped to 0–100%)</span></div>""")
            rows = [f'<tr><td><b style="color:{COLORS[key]}">{key}</b></td>'
                    f'<td>{v["raises"]:.1f}</td><td>{v["non_raises"]:.1f}</td><td><b>{pct(v["mean"])}</b></td>'
                    f'<td style="width:38%">{interval_bar(v["mean"], v["lo"], v["hi"], COLORS[key])}</td></tr>'
                    for key, v in (("strong", s), ("weak", w))]
            html(f'<div class="muted" style="margin:.5rem 0 .2rem">Posterior over P(you raise): '
                 f'<span style="color:{COLORS["strong"]}">■</span> with a strong hand '
                 f'<span style="color:{COLORS["weak"]}">■</span> with a weak hand</div>'
                 + svg_beta_curves([("strong", COLORS["strong"], s["raises"], s["non_raises"]),
                                    ("weak", COLORS["weak"], w["raises"], w["non_raises"])]))
            html(f"""<table class="read bayes"><tr><th>Hand</th><th>Raised</th><th>Didn't</th><th>Posterior</th>
<th>90% interval</th></tr>{''.join(rows)}</table>
<p class="muted" style="margin-top:.3rem">Counts include the prior (2 vs 1 imaginary observations), and
older showdowns fade slowly, so the model can follow a change of style.</p>""")

    # ---- the AI's decisions ----
    with thinking_tab:
        decisions = match.decisions if (live or match.hand_over) else []
        if not decisions:
            html('<p class="muted">' + (
                "Its reasoning for this hand appears here once the hand is over "
                "(or switch on live reasoning in ⚙️)." if not live and not match.hand_over
                else "The AI hasn't acted yet this hand.") + "</p>")
        for d in decisions:
            when = "before the public card" if d.round == 0 else "after the public card"
            evs = sorted(d.ev.items(), key=lambda kv: -kv[1])
            pills = "".join(f'<span class="ev{" best" if a == d.action else ""}">{a} {v:+.2f}</span>'
                            for a, v in evs)
            belief = ""
            if d.belief_steps:
                prior, post = d.belief_steps[0][1], d.belief_steps[-1][1]
                how = ", ".join(lbl for lbl, _ in d.belief_steps[1:]) or "no action from you yet"
                belief = (f'<div class="muted" style="margin:.45rem 0 .15rem">What it believed your card was '
                          f'<span style="opacity:.8">(Bayes\' rule: {how}; raise trust {pct(d.trust)})</span>:</div>'
                          + belief_rows(prior, post))
            html(f"""<div class="dec"><div class="head"><b>It {ACTION_WORDS[d.action]}</b> {when}
<span class="pill">{d.win_chance:.0%} to win at showdown</span></div>
<div class="muted" style="margin-bottom:.2rem">Expected chips for each option:</div>{pills}{belief}</div>""")

    # ---- the match so far ----
    with history_tab:
        if running:
            # start from 0 chips before hand 1, so the first result shows as a step
            chips_so_far = [0.0] + running
            st.line_chart(pd.DataFrame({"your chips": chips_so_far},
                                       index=pd.RangeIndex(0, len(chips_so_far), name="hand")),
                          height=170)
        else:
            html('<p class="muted">Your chip graph appears after the first hand.</p>')
        if match.history:
            rows = [{"#": h.number, "you": card_label(h.human_card),
                     "AI": card_label(h.ai_card) if h.showdown or peek else "hidden",
                     "public": card_label(h.public_card) if h.public_card else "-",
                     "chips": f"{h.human_chips:+.0f}"} for h in reversed(match.history)]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         height=38 + 35 * min(len(rows), 6))
            style = match.your_style()
            n = sum(style.values())
            html('<p class="muted" style="margin-top:.4rem">Your actual play: '
                 + ", ".join(f"{a} {c / n:.0%}" for a, c in style.items()) + "</p>")
