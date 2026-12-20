"""Generate clean SVG forest plot of 10% fixed-budget alert gains from brr.csv."""

from pathlib import Path

import pandas as pd


def _fmt(value: float, sign: bool = False, lang: str = "es") -> str:
    text = f"{value:+.2f}" if sign else f"{value:.2f}"
    text = text.replace("-", "−")
    return text.replace(".", ",") if lang == "es" else text


def build_alerts_svg(brr_csv: Path, output_svg: Path, lang: str = "es") -> None:
    brr = pd.read_csv(brr_csv)
    sub = brr[
        (brr["cohort"] == "age_sex_50_64")
        & (brr["model"] == "full_xray")
        & (brr["reference"] == "baseline")
        & (brr["metric"] == "hits_per_1000")
        & (brr["budget"] == 0.10)
    ].set_index("endpoint")

    if lang == "en":
        specs = [
            ("all_cause_10y", "All-cause mortality"),
            ("circulatory_10y", "Circulatory mortality"),
            ("vascular_10y", "Vascular composite"),
        ]
        title = "Difference in cases identified per 1,000 radiographs at 10%"
        desc = "Frozen full-radiograph embeddings without annotations vs age and sex in 2,269 adults aged 50–64 (227 alerts). 95% BRR intervals."
        heading = "Additional cases identified per 1,000 radiographs (10% budget)"
        subtitle = "Full-radiograph embeddings (annotation-free) vs age &amp; sex · aged 50–64 · n = 2,269 · 227 alerts · 95% BRR CI"
        col_hdr = "Difference (95% CI)"
        joiner = " to "
        footnote = "10-year mortality in NHANES II. Each endpoint uses an endpoint-specific logistic model under PSU-grouped nested validation."
    else:
        specs = [
            ("all_cause_10y", "Mortalidad total"),
            ("circulatory_10y", "Mortalidad circulatoria"),
            ("vascular_10y", "Compuesto vascular"),
        ]
        title = "Diferencia en casos identificados por 1.000 radiografías al 10 %"
        desc = "Embeddings congelados de placa completa sin anotaciones frente a edad y sexo en 2.269 adultos de 50 a 64 años (227 avisos). Intervalos BRR del 95 %."
        heading = "Casos adicionales identificados por 1.000 radiografías (cupo del 10 %)"
        subtitle = "Embeddings de placa completa (sin anotaciones) frente a edad y sexo · 50–64 años · n = 2.269 · 227 avisos · IC 95 % BRR"
        col_hdr = "Diferencia (IC 95 %)"
        joiner = " a "
        footnote = "Mortalidad a 10 años en NHANES II. Cada desenlace utiliza un modelo logístico específico bajo validación anidada por UPM."

    lo_x, hi_x = -16.0, 16.0
    x0, x1 = 230.0, 680.0

    def map_x(val: float) -> float:
        return x0 + (val - lo_x) / (hi_x - lo_x) * (x1 - x0)

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 300" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{desc}</desc>',
        '<rect width="980" height="300" rx="10" fill="#f7f9fa"/>',
        '<g font-family="system-ui, -apple-system, sans-serif" fill="#182a38">',
        f'<text x="26" y="36" font-size="19" font-weight="700">{heading}</text>',
        f'<text x="26" y="62" font-size="14" fill="#445766">{subtitle}</text>',
        f'<text x="720" y="98" font-size="13" font-weight="600">{col_hdr}</text>',
    ]
    for tick in (-15, -10, -5, 0, 5, 10, 15):
        px = map_x(tick)
        stroke = "#4b6070" if tick == 0 else "#d5dfe5"
        width = "1.5" if tick == 0 else "1"
        lines.append(f'<path d="M{px:.2f} 106V242" stroke="{stroke}" stroke-width="{width}"/>')
        label = f"+{tick}" if tick > 0 else (f"−{abs(tick)}" if tick < 0 else "0")
        lines.append(f'<text x="{px:.2f}" y="98" text-anchor="middle" font-size="13">{label}</text>')

    for idx, (ep, label) in enumerate(specs):
        row = sub.loc[ep]
        y = 132 + idx * 46
        xa, xm, xb = map_x(float(row["lo"])), map_x(float(row["delta"])), map_x(float(row["hi"]))
        ci_text = (
            f"{_fmt(float(row['delta']), True, lang)} "
            f"({_fmt(float(row['lo']), True, lang)}{joiner}{_fmt(float(row['hi']), True, lang)})"
        )
        lines.append(f'<text x="26" y="{y + 5}" font-size="15">{label}</text>')
        lines.append(f'<path d="M{xa:.2f} {y}H{xb:.2f}" stroke="#0f6b60" stroke-width="3.5" stroke-linecap="round"/>')
        lines.append(f'<circle cx="{xm:.2f}" cy="{y}" r="6" fill="#0f6b60" stroke="#ffffff" stroke-width="1.8"/>')
        lines.append(f'<text x="720" y="{y + 5}" font-size="14">{ci_text}</text>')

    lines.append(f'<text x="26" y="276" font-size="13" fill="#526574">{footnote}</text>')
    lines.append("</g></svg>")
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    output_svg.write_text("\n".join(lines) + "\n", encoding="utf-8")
