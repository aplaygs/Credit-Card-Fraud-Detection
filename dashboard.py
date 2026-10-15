"""Read-only dashboard for the published aggregate report."""

from pathlib import Path
from typing import Annotated, Literal, Self

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator

ModelName = Literal["LR", "LR balanced", "CatBoost", "CatBoost balanced"]
Rate = Annotated[float, Field(ge=0, le=1)]


class Counts(BaseModel):
    model_config = ConfigDict(strict=True)
    n: NonNegativeInt
    tp: NonNegativeInt
    fp: NonNegativeInt
    fn: NonNegativeInt


class Metrics(Counts):
    k: NonNegativeInt
    recall: Rate | None
    precision: Rate | None
    ap: Rate | None

    @model_validator(mode="after")
    def check_budget(self) -> Self:
        if self.k != self.n // 200 or self.tp + self.fp != self.k or self.k + self.fn > self.n:
            raise ValueError("Inconsistent review counts")
        return self


class Band(Counts):
    band: str = Field(min_length=1, max_length=100)


class Overlap(BaseModel):
    both: NonNegativeInt
    only_lr: NonNegativeInt
    only_cb: NonNegativeInt
    neither: NonNegativeInt


class Report(BaseModel):
    winner: ModelName
    validation: dict[ModelName, Metrics]
    test: dict[ModelName, Metrics]
    errors: dict[ModelName, list[Band]]
    overlap: Overlap

    @model_validator(mode="after")
    def check_finalists(self) -> Self:
        if self.winner not in self.test or not self.test.keys() <= self.validation.keys():
            raise ValueError("Missing finalist")
        for model, metrics in self.test.items():
            bands = self.errors.get(model, [])
            if not bands or any(
                sum(getattr(row, field) for row in bands) != getattr(metrics, field)
                for field in ("n", "tp", "fp", "fn")
            ):
                raise ValueError("Inconsistent error bands")
        return self


def pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}".replace(".", ",")


def errors_chart(bands: list[Band]) -> go.Figure:
    chart = go.Figure()
    for title, color, counts in (
        ("Ложные тревоги", "#3575D3", [row.fp for row in bands]),
        ("Пропуски", "#E17D36", [row.fn for row in bands]),
    ):
        chart.add_bar(
            name=title,
            x=[row.band for row in bands],
            y=counts,
            customdata=[row.n for row in bands],
            marker_color=color,
            text=counts,
            textposition="outside",
            cliponaxis=False,
            hovertemplate=title + " · %{y}<br>Всего операций · %{customdata}<extra></extra>",
        )
    chart.update_layout(
        barmode="group",
        height=330,
        margin={"t": 40, "b": 20, "l": 0, "r": 0},
        legend={"orientation": "h", "y": 1.15},
        xaxis={"type": "category", "title": "Сумма операции"},
        yaxis={"rangemode": "tozero", "title": "Число ошибок"},
    )
    return chart


def main() -> None:
    st.set_page_config(page_title="Проверка транзакций", layout="wide")
    st.title("Очередь на проверку")
    try:
        path = Path(__file__).resolve().parent / "reports" / "results.json"
        report = Report.model_validate_json(path.read_bytes(), strict=True)
    except FileNotFoundError:
        st.info("Отчёт ещё не готов. Для просмотра нужен файл reports/results.json.")
        return
    except (OSError, ValueError):
        st.error("Не удалось прочитать отчёт. Проверьте структуру и суммы в reports/results.json.")
        return

    left, right = st.columns([2, 1])
    left.caption("WORLDLINE / ULB   ·   ТЕСТОВЫЙ ПЕРИОД")
    left.write(
        f"Лимит ручной проверки — **0,5%** операций. "
        f"По итогам валидации выбрана модель **{report.winner}**."
    )
    options = list(report.test)
    selected = right.selectbox("Модель для анализа", options, index=options.index(report.winner))
    test = report.test[selected]
    st.subheader(f"Обнаружено {test.tp} из {test.tp + test.fn} случаев мошенничества")
    st.caption(f"В очереди {test.k} из {test.n:,} операций".replace(",", " "))
    for column, (label, value) in zip(
        st.columns(4),
        [
            ("Полнота", pct(test.recall)),
            ("Точность очереди", pct(test.precision)),
            ("Ложные тревоги", str(test.fp)),
            ("Пропуски", str(test.fn)),
        ],
        strict=True,
    ):
        column.metric(label, value, border=True)

    st.subheader("В каких диапазонах сумм модель ошибается")
    st.plotly_chart(errors_chart(report.errors[selected]))
    st.caption(
        "Границы определены на обучающей выборке. Размеры групп различаются. "
        "Наведите курсор на столбец, чтобы увидеть число операций в группе."
    )
    st.subheader("Сравнение моделей")
    overlap = report.overlap
    st.write(
        f"Совпадения на тесте — **{overlap.both}**. "
        f"Только логистическая регрессия выявила **{overlap.only_lr}**, "
        f"только CatBoost — **{overlap.only_cb}**. Обе модели пропустили **{overlap.neither}**."
    )
    rows = [
        {
            "Период": period,
            "Модель": name,
            "Проверено": m.k,
            "Найдено": m.tp,
            "Recall@K": pct(m.recall),
            "Precision@K": pct(m.precision),
            "AP": "—" if m.ap is None else f"{m.ap:.4f}",
        }
        for period, models in (("Валидация", report.validation), ("Тест", report.test))
        for name, m in models.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "AP — средняя точность по всему ранжированию. В тесте участвует один вариант "
        "каждого алгоритма. Очередь строится после окончания периода. "
        "Два дня данных не позволяют оценить стабильность модели в долгосрочной перспективе."
    )


if __name__ == "__main__":
    main()
