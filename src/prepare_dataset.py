import csv
import random

random.seed(42)

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

cc_rows = []
background_rows = []
normal_rows = []
background_seen = 0

with open(r"data\capture20110817.binetflow",
          encoding="utf-8", errors="replace", newline="") as f:

    for row in csv.DictReader(f):
        label = row["Label"]

        if "-CC" in label:
            cc_rows.append(row)

        elif "Background" in label:
            background_seen += 1
            if len(background_rows) < 15000:
                background_rows.append(row)
            else:
                position = random.randint(1, background_seen)
                if position <= 15000:
                    background_rows[position - 1] = row

        elif "From-Normal" in label or "To-Normal" in label:
            normal_rows.append(row)

selected = cc_rows + background_rows + normal_rows
random.shuffle(selected)

with open(r"data\ctu13_scenario9_sample.csv",
          "w", encoding="utf-8", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=features + ["Target"])
    writer.writeheader()

    for row in selected:
        output = {key: row[key] for key in features}
        output["Target"] = 1 if "-CC" in row["Label"] else 0
        writer.writerow(output)

print("C&C records:", len(cc_rows))
print("Background records:", len(background_rows))
print("Normal records:", len(normal_rows))
print("Total selected:", len(selected))
print("Dataset saved successfully.")
