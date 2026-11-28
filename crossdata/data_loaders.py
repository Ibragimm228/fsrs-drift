import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
SEED = 42
SOURCES = {
    "Duolingo HLR": (
        "https://dataverse.harvard.edu/api/access/datafile/3091087",
        379004009,
        "used; deterministic 1/8 user sample",
    ),
    "ASSISTments 2009–2010": (
        (
            "https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/"
            "skill-builder-data-2009-2010"
        ),
        64412812,
        "used; publisher's corrected collapsed-skill CSV",
    ),
    "ASSISTments 2012–2013": (
        "https://base.ustc.edu.cn/data/ASSISTment/2012-2013-data-with-predictions-4-final.zip",
        576365408,
        "public mirror; not evaluated",
    ),
    "EdNet KT1": ("https://bit.ly/ednet_kt1", 1201163816, "used; random sample of 12,000 student files"),
    "Junyi 2015": (
        "https://base.ustc.edu.cn/data/JunyiAcademy_Math_Practicing_Log/junyi.rar",
        1295551222,
        "public noncommercial mirror; not evaluated",
    ),
}


def prepare(frame, keys, *, gap=None, session_col=None, exclude_ambiguous=False):
    if not len(frame) or frame[keys].isna().any().any():
        raise ValueError("empty input or missing interaction key")
    redundant = frame.duplicated()
    clean = frame.loc[~redundant]
    ambiguous = clean.duplicated(keys, keep=False)
    if ambiguous.any() and not exclude_ambiguous:
        raise ValueError("conflicting records for an interaction key")
    clean = clean.loc[~ambiguous].sort_values(["student", "time"], kind="stable").reset_index(drop=True)
    if clean.empty:
        raise ValueError("no unambiguous interactions")
    if clean.duplicated(keys).any():
        raise ValueError("duplicate interactions after cleanup")
    student = clean.student.ne(clean.student.shift())
    delta = clean.time.diff()
    if (delta[~student] < 0).any():
        raise ValueError("nonchronological interactions")
    if "bundle" in clean:
        positions = np.arange(len(clean))
        last = clean.assign(position=positions).groupby(["student", "bundle"]).position.transform("max")
        previous_barrier = np.r_[-1, np.maximum.accumulate(last.to_numpy())[:-1]]
        batch = student | ((positions > previous_barrier) & delta.gt(0))
    else:
        batch = student | delta.gt(0)
    session = student | (batch & delta.gt(gap)) if gap is not None else (
        student | clean[session_col].ne(clean[session_col].shift())
    )
    clean["batch"] = batch.cumsum()
    clean["session"] = session.cumsum()
    return clean, {
        "removed_exact_duplicates": int(redundant.sum()),
        "excluded_ambiguous_rows": int(ambiguous.sum()),
        "duplicate_interaction_keys": 0,
        "negative_time_transitions": 0,
        "prediction_batches": int(batch.sum()),
        "session_blocks": int(session.sum()),
    }


def assist2009():
    frame = pd.read_csv(
        DATA / "assist2009.csv", encoding="latin1",
        usecols=["user_id", "order_id", "assignment_id", "problem_id", "skill_id", "correct"],
        dtype={"skill_id": str},
    ).rename(columns={
        "user_id": "student", "order_id": "time", "problem_id": "item",
        "skill_id": "skill", "assignment_id": "assignment", "correct": "y",
    })
    if not frame.y.isin([0, 1]).all():
        raise ValueError("nonbinary ASSISTments outcome")
    frame["n"] = 1
    frame["skill"] = frame.skill.fillna("unknown").map(lambda s: "_".join(sorted(s.split("_"))))
    return prepare(frame, ["student", "time"], session_col="assignment")


def duolingo():
    dtypes = {
        "user_id": str, "timestamp": "int64", "delta": "float64", "history_seen": "int32",
        "history_correct": "int32", "session_seen": "int16", "session_correct": "int16",
        "lexeme_string": str, "lexeme_id": str, "learning_language": str, "p_recall": "float64",
    }
    sample = []
    for chunk in pd.read_csv(
        DATA / "duolingo.csv.gz", chunksize=250_000, usecols=list(dtypes), dtype=dtypes,
    ):
        users = pd.util.hash_pandas_object(chunk.user_id, index=False).to_numpy()
        sample.append(chunk.loc[users % 8 == 0].copy())
    frame = pd.concat(sample, ignore_index=True).rename(columns={
        "user_id": "student", "timestamp": "time", "session_seen": "n",
        "session_correct": "right", "history_correct": "prior_right",
    })
    if (frame.n <= 0).any() or not frame.right.between(0, frame.n).all():
        raise ValueError("invalid Duolingo session counts")
    frame["y"] = frame.right / frame.n
    if not np.allclose(frame.y, frame.p_recall, atol=1e-6):
        raise ValueError("inconsistent Duolingo session recall")
    frame["prior_wrong"] = frame.history_seen - frame.prior_right
    if (frame[["prior_wrong", "prior_right", "delta"]] < 0).any().any():
        raise ValueError("invalid Duolingo history")
    frame["item"] = frame.learning_language + ":" + frame.lexeme_string
    return prepare(
        frame, ["student", "time", "learning_language", "lexeme_id"],
        gap=3600, exclude_ambiguous=True,
    )


def ednet():
    with ZipFile(DATA / "ednet-contents.zip") as archive:
        name = next(name for name in archive.namelist() if Path(name).name == "questions.csv")
        with archive.open(name) as file:
            questions = pd.read_csv(file).set_index("question_id")
    answers = questions.correct_answer.to_dict()
    skills = questions.tags.fillna("unknown").map(lambda s: ";".join(sorted(s.split(";")))).to_dict()
    rows = []
    unanswered = 0
    with ZipFile(DATA / "ednet.zip") as archive:
        files = sorted(n for n in archive.namelist() if n.startswith("KT1/u") and n.endswith(".csv"))
        for i in np.random.default_rng(SEED).choice(len(files), size=12_000, replace=False):
            name = files[i]
            with archive.open(name) as file:
                source = csv.DictReader(line.decode("ascii") for line in file)
                student = int(Path(name).stem[1:])
                for row in source:
                    item = row["question_id"]
                    answer = row["user_answer"]
                    if not answer:
                        unanswered += 1
                        continue
                    if answer not in ("a", "b", "c", "d"):
                        raise ValueError("invalid EdNet answer")
                    rows.append((
                        student, int(row["timestamp"]), int(row["solving_id"]), item,
                        skills[item], int(answer == answers[item]), 1,
                    ))
    frame = pd.DataFrame(rows, columns=["student", "time", "bundle", "item", "skill", "y", "n"])
    clean, audit = prepare(
        frame, ["student", "bundle", "item"], gap=3_600_000, exclude_ambiguous=True,
    )
    audit["excluded_blank_answers"] = unanswered
    return clean, audit
