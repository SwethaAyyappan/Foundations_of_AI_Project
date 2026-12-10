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
from ui.game import HUMAN, Match, card_label, describe_trust  # noqa: E402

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

The AI starts knowing nothing about you and builds a model of your play with every hand.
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
with right:
    thinking_tab, read_tab, history_tab = st.tabs(["🧠 AI's thinking", "🔍 Its read on you", "📈 Match"])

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
            html(f"""<div class="dec"><div class="head"><b>It {ACTION_WORDS[d.action]}</b> {when}
<span class="pill">{d.win_chance:.0%} to win at showdown</span></div>
<div class="muted" style="margin-bottom:.2rem">Expected chips for each option:</div>{pills}</div>""")

    with read_tab:
        read = match.read_on_you()
        html(f"""<div><b>Trust in your raises: {read['trust']:.0%}</b>
<div class="bar"><div style="width:{read['trust'] * 100:.0f}%"></div></div>
<div class="muted">It {describe_trust(read)}. Learned from hands that reached showdown.</div></div>""")
        rows = "".join(
            f"<tr><td>{r['situation']}</td><td>{r['seen']:.0f}</td>"
            + "".join(f'<td style="background:rgba(224,71,91,{0.12 + 0.6 * r[k]:.2f})">{r[k]:.0%}</td>'
                      for k in ("fold", "check/call", "raise")) + "</tr>"
            for r in read["contexts"])
        html(f"""<p style="margin:.9rem 0 .3rem"><b>How often it expects you to…</b>
<span class="muted">(round 1 = before the public card)</span></p>
<table class="read"><tr><th>Situation</th><th>Seen</th><th>Fold</th><th>Check / call</th><th>Raise</th></tr>
{rows}</table>""")
        style = match.your_style()
        n = sum(style.values())
        if n:
            html('<p class="muted" style="margin-top:.6rem">How you have actually played: '
                 + ", ".join(f"{a} {c / n:.0%}" for a, c in style.items()) + "</p>")
        if read["resets"]:
            html(f'<p class="muted">It noticed you change style {read["resets"]} time(s) '
                 "and reset its estimates.</p>")

    with history_tab:
        if len(running) > 1:
            st.line_chart(pd.DataFrame({"your chips": running}, index=pd.RangeIndex(1, len(running) + 1,
                                                                                    name="hand")),
                          height=190)
        else:
            html('<p class="muted">Your chip graph appears after two hands.</p>')
        if match.history:
            rows = [{"#": h.number, "you": card_label(h.human_card),
                     "AI": card_label(h.ai_card) if h.showdown or peek else "hidden",
                     "public": card_label(h.public_card) if h.public_card else "-",
                     "chips": f"{h.human_chips:+.0f}"} for h in reversed(match.history)]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         height=38 + 35 * min(len(rows), 6))
