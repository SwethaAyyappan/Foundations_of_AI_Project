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
from ui.game import AI, HUMAN, Match, card_label, describe_trust  # noqa: E402

st.set_page_config(page_title="Leduc Hold'em vs the adaptive AI", page_icon="🃏", layout="wide")

st.markdown("""
<style>
.card {display:inline-block; width:72px; height:100px; border-radius:10px; margin:4px;
       background:#fff; border:2px solid #333; color:#111; font-size:34px; font-weight:700;
       text-align:center; line-height:100px; box-shadow:2px 3px 6px rgba(0,0,0,.25);}
.card.red {color:#c0392b;}
.card.back {background:repeating-linear-gradient(45deg,#1f4e79,#1f4e79 8px,#2c6aa0 8px,#2c6aa0 16px);
            border-color:#173b5c;}
.card.empty {background:transparent; border:2px dashed #888; box-shadow:none;}
.felt {background:#0e5a36; border-radius:18px; padding:16px 20px; color:#f4f4f4;}
.felt .label {font-size:14px; opacity:.85; margin-top:6px;}
.felt .pot {font-size:22px; font-weight:700;}
</style>
""", unsafe_allow_html=True)

ACTION_WORDS = {"fold": "folds", "check": "checks", "call": "calls", "raise": "raises"}


def card_html(card, hidden=False):
    if hidden:
        return '<span class="card back"></span>'
    if not card:
        return '<span class="card empty"></span>'
    red = " red" if card[0] == "H" else ""
    return f'<span class="card{red}">{card_label(card)}</span>'


def describe_actions(actions):
    """['You raise', 'AI calls', '— public card —', ...] for one hand."""
    lines, rnd, counter = [], 0, 0
    for pid, action in actions:
        who = "You" if pid == HUMAN else "AI"
        verb = action if pid == HUMAN else ACTION_WORDS[action]
        lines.append(f"{who} {verb}")
        if action == "raise":
            counter = 1
        elif action != "fold":
            counter += 1
            if counter >= 2 and rnd == 0:
                lines.append("— public card —")
                rnd, counter = 1, 0
    return lines


# ---------------- state ----------------
if "match" not in st.session_state:
    st.session_state.match = Match()
    st.session_state.match.new_hand()
match: Match = st.session_state.match


def new_match():
    st.session_state.match = Match()
    st.session_state.match.new_hand()


def play(action):
    match.act(action)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    live = st.toggle("Show the AI's reasoning during the hand", value=False,
                     help="Off: you see why it played as it did once the hand is over. "
                          "On: you see it straight away (good for demos, but it hints at its card).")
    peek = st.toggle("Peek at the AI's card", value=False)
    st.button("New match (wipe the AI's memory of you)", on_click=new_match, width="stretch")
    st.divider()
    st.markdown("""
**Rules (Leduc Hold'em)**
- Deck: J, Q, K in two suits (6 cards). You each get one card.
- Blinds 1 and 2. Bets are 2 chips before the public card, 4 after.
- At most 2 raises per round.
- At showdown, pairing the public card wins; otherwise the higher card wins.
""")

# ---------------- header ----------------
st.title("🃏 Can you beat an AI that learns you?")
st.caption("Leduc Hold'em against the adaptive agent from this project. It starts knowing nothing "
           "about you and builds a model of your play with every hand.")

total, running = match.score()
hands = len(match.history)
m1, m2, m3 = st.columns(3)
m1.metric("Hands played", hands)
m2.metric("Your chips", f"{total:+.0f}")
m3.metric("Per hand", f"{(total / hands if hands else 0):+.2f}")

left, right = st.columns([1, 1], gap="large")

# ---------------- table ----------------
with left:
    t = match.table()
    last = match.history[-1] if match.hand_over and match.history else None
    show_ai = peek or (last is not None and last.showdown)

    st.markdown(f"""
<div class="felt">
  <div class="label">AI · bet {t['ai_bet']}</div>
  {card_html(t['ai_card'], hidden=not show_ai)}
  <div style="margin:14px 0">
    <span class="pot">Pot {t['pot']}</span>
    <span style="margin-left:18px">{card_html(t['public_card'])}</span>
    <span class="label">public card</span>
  </div>
  <div class="label">You · bet {t['your_bet']}</div>
  {card_html(t['your_card'])}
</div>
""", unsafe_allow_html=True)

    lines = describe_actions(t["actions"])
    st.markdown("**This hand:** " + (" → ".join(lines) if lines else "you act first"))

    if match.your_turn():
        cost = t["ai_bet"] - t["your_bet"]
        rnd = 0 if t["public_card"] is None else 1
        labels = {"fold": "Fold", "check": "Check", "call": f"Call {cost}",
                  "raise": f"Raise {cost + RAISE_AMOUNT[rnd]}"}
        legal = match.legal_actions()
        order = [a for a in ("fold", "check", "call", "raise") if a in legal]
        if "check" in order and "fold" in order:
            order.remove("fold")          # folding when you can check for free is never useful
        cols = st.columns(len(order))
        for col, action in zip(cols, order):
            col.button(labels[action], key=f"act_{action}", on_click=play, args=(action,),
                       width="stretch", type="primary" if action == "raise" else "secondary")
    elif last is not None:
        if last.human_chips > 0:
            st.success(f"You won {last.human_chips:.0f} chips.")
        elif last.human_chips < 0:
            st.error(f"You lost {-last.human_chips:.0f} chips.")
        else:
            st.info("Split pot.")
        if last.showdown:
            st.caption(f"Showdown: your {card_label(last.human_card)} vs the AI's "
                       f"{card_label(last.ai_card)}, public card {card_label(last.public_card)}.")
        else:
            folder = "You" if last.actions[-1][0] == HUMAN else "The AI"
            st.caption(f"{folder} folded, so no cards were shown.")
        st.button("Deal next hand", on_click=match.new_hand, type="primary", width="stretch")

    if len(running) > 1:
        st.markdown("**Your chips over the match**")
        st.line_chart(pd.DataFrame({"your chips": running}, index=range(1, len(running) + 1)),
                      height=200)

# ---------------- what the AI is thinking ----------------
with right:
    st.subheader("What the AI is thinking")
    decisions = match.decisions if (live or match.hand_over) else []
    if not decisions:
        st.caption("Its reasoning appears here once the hand is over."
                   if not live and not match.hand_over else "The AI hasn't acted yet this hand.")
    for d in decisions:
        when = "before the public card" if d.round == 0 else "after the public card"
        st.markdown(f"**It {ACTION_WORDS[d.action]}** ({when}) · "
                    f"chance to win at showdown **{d.win_chance:.0%}**")
        ev = pd.DataFrame({"expected chips": d.ev}).sort_values("expected chips", ascending=False)
        st.dataframe(ev.style.format("{:+.2f}").highlight_max(color="#cfe8d5"),
                     width="stretch")

    st.subheader("The AI's read on you")
    st.caption("Round 1 is before the public card, round 2 after it.")
    read = match.read_on_you()
    st.metric("Trust in your raises", f"{read['trust']:.0%}")
    st.caption(f"It {describe_trust(read)}. Learned from the hands that reached showdown.")
    st.markdown("**How often it expects you to…**")
    read_table = pd.DataFrame(read["contexts"]).set_index("situation")
    read_table.index.name = None
    st.dataframe(
        read_table.style
        .format({"seen": "{:.0f}", "fold": "{:.0%}", "check/call": "{:.0%}", "raise": "{:.0%}"})
        .background_gradient(cmap="Reds", subset=["fold", "check/call", "raise"], vmin=0, vmax=1),
        width="stretch",
        column_config={"seen": st.column_config.Column("seen", help="How many of your actions it has seen")})
    if read["resets"]:
        st.caption(f"It noticed you change style {read['resets']} time(s) and reset its estimates.")

    style = match.your_style()
    n = sum(style.values())
    if n:
        st.markdown("**How you have actually played:** " +
                    ", ".join(f"{a} {c / n:.0%}" for a, c in style.items()))

# ---------------- history ----------------
if match.history:
    with st.expander(f"Hand history ({len(match.history)} hands)"):
        rows = [{"#": h.number, "you": card_label(h.human_card),
                 "AI": card_label(h.ai_card) if h.showdown or peek else "hidden",
                 "public": card_label(h.public_card) if h.public_card else "-",
                 "actions": " → ".join(describe_actions(h.actions)),
                 "your chips": h.human_chips} for h in reversed(match.history)]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
