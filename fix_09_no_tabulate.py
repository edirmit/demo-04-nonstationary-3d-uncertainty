from pathlib import Path

path = Path("scripts/09_finalize_demo04_package.py")

if not path.exists():
    raise FileNotFoundError(path)

text = path.read_text(encoding="utf-8")

helper = r'''
def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Tabulate paketine ihtiyaç duymadan basit markdown tablo üretir."""

    df2 = df.copy()

    for col in df2.columns:
        if pd.api.types.is_float_dtype(df2[col]):
            df2[col] = df2[col].map(lambda x: f"{x:.6g}" if pd.notna(x) else "")
        else:
            df2[col] = df2[col].astype(str)

    headers = list(df2.columns)
    rows = df2.values.tolist()

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")

    return "\n".join(lines)
'''

if "def dataframe_to_markdown(" not in text:
    marker = "\ndef write_readme("
    if marker not in text:
        raise RuntimeError("def write_readme marker bulunamadi.")
    text = text.replace(marker, "\n" + helper + marker)

text = text.replace(
    "metrics.to_markdown(index=False)",
    "dataframe_to_markdown(metrics)"
)

path.write_text(text, encoding="utf-8")

print("09_finalize_demo04_package.py tabulate gerektirmeyecek sekilde duzeltildi.")
