from pathlib import Path

pst_path = Path("demo04_ies.pst")

if not pst_path.exists():
    raise FileNotFoundError("demo04_ies.pst bulunamadi.")

lines = pst_path.read_text(encoding="utf-8", errors="ignore").splitlines()

out_lines = []
i = 0

while i < len(lines):
    line = lines[i]
    out_lines.append(line)

    if line.strip().lower().startswith("* model input/output"):
        i += 1

        # Eski hatali model input/output blogunu sonraki * block'a kadar atla
        while i < len(lines) and not lines[i].strip().startswith("*"):
            i += 1

        # Dogru relative model input/output satirlari
        out_lines.append("pilot_point_parameters.csv.tpl pilot_point_parameters.csv")
        out_lines.append("model_outputs.dat.ins model_outputs.dat")

        # Sonraki * block'u kaybetmemek icin continue
        continue

    i += 1

fixed_text = "\n".join(out_lines) + "\n"
pst_path.write_text(fixed_text, encoding="utf-8")

print("demo04_ies.pst model input/output blogu duzeltildi.")
