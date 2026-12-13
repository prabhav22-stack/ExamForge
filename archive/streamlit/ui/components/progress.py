"""Study summaries derived from the saved ledger. No synthetic attempts."""
from datetime import date
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.practice.attempt_store import NEG_PENALTY
from ui.labels import subject_label

PAST_PAPER_MOCKS = ["FULL_150_MOCK", "FULL_MOCK"]
# Reconstructed mocks are random mixed-year samples — never blended into
# past-paper averages/bests. Kept separate for explicit reporting only.
RECONSTRUCTED_MOCKS = ["RECONSTRUCTED_MOCK"]
MOCKS = PAST_PAPER_MOCKS + RECONSTRUCTED_MOCKS  # legacy alias
INDIGO = "#818CF8"
MINT = "#34D399"


def daily_counts(attempts, today=None):
    days = pd.date_range(end=today or date.today(), periods=84)
    if attempts is None or "created_at" not in getattr(attempts, "columns", []):
        return pd.Series(0, index=days)
    dates = pd.to_datetime(attempts.created_at.astype(str).str[:10], errors="coerce")
    return dates.value_counts().reindex(days, fill_value=0)


def goal(done, target, streak, due):
    percent = min(100, int(100 * done / max(1, target)))
    streak_label = f"{streak} day{'s' if streak != 1 else ''}" if streak else "0 days"
    st.html(f"""<div class="ef-target">
        <div class="ef-ring" style="--fill:{percent}%"><b>{percent}%</b></div>
        <div><strong>Daily goal</strong><div>{done:,} / {target:,} questions</div></div>
        </div><div class="ef-pair">
        <div>Study streak<strong>{streak_label}</strong></div>
        <div>Due for review<strong>{due:,}</strong></div></div>""")
    if percent == 100:
        st.success("Daily goal reached", icon=":material/check_circle:")


def chart(trace, key, height=235, **layout):
    fig = go.Figure(trace)
    fig.update_layout(height=height, margin=dict(l=4, r=8, t=12, b=5),
                      showlegend=False, **layout)
    st.plotly_chart(fig, key=key, width="stretch", config={"displayModeBar": False,
                                                         "scrollZoom": False})


def activity(attempts, target):
    counts = daily_counts(attempts)
    week = counts.tail(7)
    active = int(week.gt(0).sum())
    st.html(f"""<div class="ef-section-head"><strong>Study activity</strong>
        <span>Last 7 days</span></div>
        <div class="ef-week-summary"><strong>{int(week.sum()):,}</strong> question{'s' if week.sum() != 1 else ''}
        &middot; {active} active day{'s' if active != 1 else ''}</div>""")
    # Scale against the goal or busiest day, whichever is larger.
    ceiling = max(1, target, int(week.max()))
    bars = "".join(
        f'<div title="{day:%d %b}: {n} questions"><b>{n}</b>'
        f'<div class="ef-track"><i style="height:{n * 100 / ceiling:.2f}%"></i></div>'
        f'<span>{day:%a}</span></div>' for day, n in week.items())
    st.html(f'<div class="ef-week">{bars}</div>')
    with st.expander("12-week history"):
        st.caption(f"Weekly goal {target * 7:,} questions. Best day {counts.max():,} questions.")
        _history(counts, week, target)


def _history(counts, week, target=50):
    cells = "".join(
        f'<span title="{day:%d %b} · {n} questions" style="--level:{min(100, 28 + n*72//max(target,1)) if n else 0}%"></span>'
        for day, n in counts.items())
    st.html(
        f'<div class="ef-calendar" role="img" aria-label="Study activity for the last 12 weeks: '
        f'{int(week.sum())} questions in 7 days, best day {int(counts.max())} questions">{cells}</div>'
    )
    st.caption("12 weeks · One column per week · Today is bottom right")


def trend(attempts, master, key, panel="Accuracy"):
    picks = attempts[attempts.outcome.isin(["CORRECT", "WRONG"])].copy()
    if picks.empty:
        st.caption("Choose an answer and finish a session to see accuracy here.")
        return
    picks["day"] = picks.created_at.astype(str).str[:10]
    picks["hit"] = picks.outcome.eq("CORRECT")
    if panel == "Accuracy":
        daily = picks.groupby("day").hit.mean().tail(30).mul(100)
        chart(go.Scatter(x=daily.index, y=daily, mode="lines+markers", line=dict(color=INDIGO, width=3),
                         fill="tozeroy", fillcolor="rgba(129,140,248,.12)",
                         hovertemplate="%{x} · %{y:.1f}%<extra></extra>"),
              key, yaxis=dict(range=[0, 105], ticksuffix="%"), xaxis=dict(type="category", nticks=6))
        delta = f" · {daily.iloc[-1]-daily.iloc[-2]:+.1f} points vs previous active day" if len(daily)>1 else ""
        st.caption(f"Latest day · {daily.iloc[-1]:.1f}% correct{delta}. Includes retries across sessions, excludes skips and blanks.")
    elif panel == "Subjects":
        scores = picks.groupby("subject_id").hit.agg(["mean", "size"]).sort_values("mean")
        labels = [subject_label(x, master) for x in scores.index]
        chart(go.Bar(y=labels, x=scores["mean"]*100, orientation="h", marker_color=MINT,
                     customdata=scores["size"], hovertemplate="%{y} · %{x:.1f}% of %{customdata}<extra></extra>"),
              key, max(170, len(labels)*36), xaxis=dict(range=[0,100], ticksuffix="%"))
        solid = scores[scores["size"] >= 10]
        if len(solid):
            best = solid.index[-1]
            st.caption(f"Strongest subject with 10+ answers · {subject_label(best,master)} · {solid.loc[best,'mean']:.0%} correct")
    else:
        pace = picks[picks.time_spent_sec.gt(0)].groupby("session_id").agg(
            seconds=("time_spent_sec","mean"), accuracy=("hit","mean"), answers=("hit","size"))
        if pace.empty:
            st.caption("No recorded question times yet.")
            return
        chart(go.Scatter(x=pace.seconds, y=pace.accuracy*100, mode="markers",
                         marker=dict(size=11,color=INDIGO), customdata=pace.answers,
                         hovertemplate="%{x:.1f}s · %{y:.1f}% · %{customdata} answers<extra></extra>"),
              key, yaxis=dict(range=[-3,103], ticksuffix="%"), xaxis=dict(title="Seconds per answer"))
        st.caption(f"Each point is one session · Median pace {pace.seconds.median():.1f} seconds per answer.")


@st.fragment
def insights(attempts, sessions, bank, master):
    panel = st.selectbox("Explore performance", ["Accuracy", "Subjects", "Pace", "Mistakes",
                                                "Penalties", "Coverage", "Mocks"])
    if panel in {"Accuracy", "Subjects", "Pace"}:
        trend(attempts, master, "explore", panel)
    elif panel == "Mocks":
        mocks = sessions[sessions["mode"].isin(PAST_PAPER_MOCKS)].sort_values("completed_at")
        reconstructed = sessions[sessions["mode"].isin(RECONSTRUCTED_MOCKS)]
        if mocks.empty and reconstructed.empty:
            st.caption("Finish a mock to start your score history.")
            return
        note = ""
        if len(reconstructed):
            note = (f" Reconstructed mocks (mixed years) shown separately: best "
                    f"{reconstructed.scaled_150_score.max():.1f} / 150 over {len(reconstructed)} attempt(s).")
        if mocks.empty:
            st.caption("No past-paper mocks yet." + note)
            return
        scores = mocks.scaled_150_score
        chart(go.Scatter(x=list(range(1,len(scores)+1)), y=scores, mode="lines+markers",
                         line=dict(color=INDIGO)), "mock_history", xaxis=dict(title="Past-paper mock number",dtick=1))
        st.caption(f"Personal best (past papers) · {scores.max():.1f} / 150 · Latest {scores.iloc[-1]:.1f} · "
                   f"Scores scaled to 150." + note)
    elif panel == "Coverage":
        if bank is None or bank.empty:
            st.caption("No eligible question bank loaded.")
            return
        frame = bank.assign(seen=bank.question_id.isin(attempts.question_id))
        table = frame.groupby(["subject_id","unit_id"]).seen.agg(["sum","size"]).reset_index()
        table["Coverage"] = (100*table["sum"]/table["size"]).round(1)
        table["Subject"] = table.subject_id.map(lambda x: subject_label(x,master))
        from ui.labels import unit_label
        table["Topic"] = table.unit_id.map(unit_label)
        st.dataframe(table.rename(columns={"sum":"Seen","size":"Available"}).sort_values("Coverage"),
                     column_order=["Subject","Topic","Seen","Available","Coverage"], hide_index=True,
                     column_config={"Coverage":st.column_config.ProgressColumn(min_value=0,max_value=100,format="%.1f%%")})
        st.caption(f"{frame.seen.sum()} of {len(frame)} eligible questions seen · Least covered topics first.")
    else:
        losses = attempts[attempts.outcome.isin(["WRONG","BLANK_PENALTY"])]
        if losses.empty:
            st.caption("No wrong answers or penalised blanks recorded.")
            return
        penalty = panel == "Penalties"
        data = losses.outcome.value_counts()*NEG_PENALTY if penalty else losses.error_tag.fillna("NONE").value_counts()
        names = [str(x).replace("_"," ").title().replace("None","Untagged") for x in data.index]
        chart(go.Bar(x=names, y=data, marker_color="#FB7185"), "loss_chart")
        st.caption(f"{data.sum():.2f} marks deducted across sessions." if penalty else
                   f"{names[0]} accounts for {data.iloc[0]} of {len(losses)} mistakes and penalised blanks.")
