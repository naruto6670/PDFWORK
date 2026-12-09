"""SM-2 spaced repetition scheduler tailored for exam mistake review."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

ReviewRating = Literal["again", "hard", "good"]


@dataclass(slots=True)
class SrsResult:
    ease_factor: float
    interval_days: int
    repetitions: int
    due_date: str  # YYYY-MM-DD
    mastery: Literal["new", "learning", "mastered"]


def compute_next_review(
    *,
    ease_factor: float,
    interval_days: int,
    repetitions: int,
    rating: ReviewRating,
    today: date | None = None,
) -> SrsResult:
    """Compute the next review schedule given current SM-2 state and user rating.

    - ``again`` (忘了): reset streak, review again tomorrow.
    - ``hard`` (模糊): slow interval growth, slight ease decrease.
    - ``good`` (掌握): standard SM-2 expansion; promotes to ``mastered`` after 3+ reps & >=14d.
    """
    base_day = today or date.today()
    ef = max(1.3, float(ease_factor or 2.5))
    reps = max(0, int(repetitions or 0))
    interval = max(0, int(interval_days or 0))

    if rating == "again":
        new_reps = 0
        new_interval = 1
        new_ef = max(1.3, round(ef - 0.20, 2))
        mastery: Literal["new", "learning", "mastered"] = "learning"
    elif rating == "hard":
        new_reps = max(1, reps)
        if interval <= 0:
            new_interval = 1
        elif interval == 1:
            new_interval = 3
        else:
            new_interval = max(interval + 1, int(round(interval * 1.3)))
        new_ef = max(1.3, round(ef - 0.12, 2))
        mastery = "learning"
    elif rating == "good":
        new_reps = reps + 1
        if new_reps == 1:
            new_interval = 1
        elif new_reps == 2:
            new_interval = 6
        else:
            new_interval = max(interval + 1, int(round(interval * ef)))
        new_ef = min(3.0, round(ef + 0.08, 2))
        mastery = "mastered" if (new_reps >= 3 and new_interval >= 14) else "learning"
    else:
        raise ValueError(f"Unsupported review rating: {rating}")

    next_due = (base_day + timedelta(days=new_interval)).isoformat()
    return SrsResult(
        ease_factor=new_ef,
        interval_days=new_interval,
        repetitions=new_reps,
        due_date=next_due,
        mastery=mastery,
    )
