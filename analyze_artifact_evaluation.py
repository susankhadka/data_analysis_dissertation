import os
import re
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


INPUT_FILE = "analysis_data.xlsx"
OUTPUT_DIR = "artifact_analysis_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


df = pd.read_excel(INPUT_FILE, keep_default_na=False, na_values=[])

# Clean column names
df.columns = [c.strip() for c in df.columns]


expected_cols = [
    "participant_id", "age_group", "role_group", "gender", "digital_skill",
    "blockchain_familiarity",
    "task1_success", "task1_time_sec", "task1_help",
    "task2_success", "task2_time_sec", "task2_help",
    "task3_success", "task3_time_sec", "task3_help",
    "task4_success", "task4_time_sec", "task4_help",
    "task5_success", "task5_time_sec", "task5_help",
    "security_q1", "privacy_q1", "privacy_q2",
    "usability_q1", "usability_q2", "usability_q3",
    "accessibility_q1", "trust_q1", "adoption_q1",
    "liked_most", "biggest_concern", "improvement_suggestion"
]

missing_expected = [c for c in expected_cols if c not in df.columns]


def clean_text(x):
    if pd.isna(x):
        return np.nan
    return str(x).strip()

def standardise_series(series, mapping):
    return series.astype(str).str.strip().str.lower().map(mapping).fillna(series)

if "age_group" in df.columns:
    age_map = {
        "18-24": "18–24", "18–24": "18–24",
        "25-34": "25–34", "25–34": "25–34",
        "35-44": "35–44", "35–44": "35–44"
    }
    df["age_group"] = standardise_series(df["age_group"], age_map)

if "role_group" in df.columns:
    role_map = {
        "student": "Student",
        "young professional": "Young Professional",
        "university staff": "University Staff"
    }
    df["role_group"] = standardise_series(df["role_group"], role_map)

if "gender" in df.columns:
    gender_map = {
        "female": "Female",
        "male": "Male",
        "prefer not to say": "Prefer not to say"
    }
    df["gender"] = standardise_series(df["gender"], gender_map)

if "digital_skill" in df.columns:
    skill_map = {
        "beginner": "Beginner",
        "intermediate": "Intermediate",
        "advanced": "Advanced"
    }
    df["digital_skill"] = standardise_series(df["digital_skill"], skill_map)

if "blockchain_familiarity" in df.columns:
    fam_map = {
        "none": "None",
        "low": "Low",
        "moderate": "Moderate",
        "high": "High"
    }
    df["blockchain_familiarity"] = standardise_series(df["blockchain_familiarity"], fam_map)


task_success_cols = [f"task{i}_success" for i in range(1, 6)]
task_time_cols = [f"task{i}_time_sec" for i in range(1, 6)]
task_help_cols = [f"task{i}_help" for i in range(1, 6)]

likert_cols = [
    "security_q1", "privacy_q1", "privacy_q2",
    "usability_q1", "usability_q2", "usability_q3",
    "accessibility_q1", "trust_q1", "adoption_q1"
]

for col in task_success_cols + task_help_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

for col in task_time_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

for col in likert_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")


validation_rows = []

for col in df.columns:
    validation_rows.append({
        "column": col,
        "dtype": str(df[col].dtype),
        "missing_count": int(df[col].isna().sum()),
        "missing_percent": round(df[col].isna().mean() * 100, 2),
        "unique_values": int(df[col].nunique(dropna=True))
    })

validation_report = pd.DataFrame(validation_rows)

# Range checks
range_checks = []

for col in task_success_cols + task_help_cols:
    if col in df.columns:
        invalid = df[~df[col].isin([0, 1]) & df[col].notna()]
        range_checks.append({
            "column": col,
            "invalid_count": len(invalid),
            "rule": "Must be 0 or 1"
        })

for col in likert_cols:
    if col in df.columns:
        invalid = df[(df[col] < 1) | (df[col] > 5)]
        invalid = invalid[df[col].notna()]
        range_checks.append({
            "column": col,
            "invalid_count": len(invalid),
            "rule": "Must be between 1 and 5"
        })

for col in task_time_cols:
    if col in df.columns:
        invalid = df[(df[col] < 0)]
        invalid = invalid[df[col].notna()]
        range_checks.append({
            "column": col,
            "invalid_count": len(invalid),
            "rule": "Must be >= 0"
        })

range_checks_df = pd.DataFrame(range_checks)


codebook_rows = [
    ["participant_id", "Participant identifier", "Text"],
    ["age_group", "Age group", "18–24 / 25–34 / 35–44"],
    ["role_group", "Role group", "Student / Young Professional / University Staff"],
    ["gender", "Gender", "Female / Male / Prefer not to say"],
    ["digital_skill", "Digital skill level", "Beginner / Intermediate / Advanced"],
    ["blockchain_familiarity", "Prior familiarity with blockchain or digital identity", "None / Low / Moderate / High"],
]

for i in range(1, 6):
    codebook_rows += [
        [f"task{i}_success", f"Task {i} success", "0=No, 1=Yes"],
        [f"task{i}_time_sec", f"Task {i} time in seconds", "Numeric"],
        [f"task{i}_help", f"Task {i} needed help", "0=No, 1=Yes"],
    ]

codebook_rows += [
    ["security_q1", "The prototype seemed secure", "Likert 1-5"],
    ["privacy_q1", "The prototype protected user privacy", "Likert 1-5"],
    ["privacy_q2", "The selective disclosure feature was useful", "Likert 1-5"],
    ["usability_q1", "The wallet sign-in process was easy to understand", "Likert 1-5"],
    ["usability_q2", "The verification result was clear and understandable", "Likert 1-5"],
    ["usability_q3", "The interface was easy to use", "Likert 1-5"],
    ["accessibility_q1", "The system seemed accessible for ordinary users", "Likert 1-5"],
    ["trust_q1", "I would trust this system for university/student verification", "Likert 1-5"],
    ["adoption_q1", "I would be willing to use a system like this in real life", "Likert 1-5"],
    ["liked_most", "What participant liked most", "Open text"],
    ["biggest_concern", "Biggest concern", "Open text"],
    ["improvement_suggestion", "Suggested improvement", "Open text"],
]

codebook_df = pd.DataFrame(codebook_rows, columns=["column", "description", "coding"])


task_rows = []

# Hardest task index uses:
# lower success is worse
# higher time is worse
# higher help is worse
for i in range(1, 6):
    s_col = f"task{i}_success"
    t_col = f"task{i}_time_sec"
    h_col = f"task{i}_help"

    if s_col in df.columns and t_col in df.columns and h_col in df.columns:
        success_rate = df[s_col].mean() * 100
        avg_time = df[t_col].mean()
        std_time = df[t_col].std()
        help_rate = df[h_col].mean() * 100

        task_rows.append({
            "task": f"Task {i}",
            "success_rate_percent": round(success_rate, 2),
            "average_time_sec": round(avg_time, 2),
            "std_time_sec": round(std_time, 2),
            "help_rate_percent": round(help_rate, 2)
        })

task_summary = pd.DataFrame(task_rows)

# Difficulty score
if not task_summary.empty:
    success_penalty = 100 - task_summary["success_rate_percent"]
    time_scaled = (task_summary["average_time_sec"] - task_summary["average_time_sec"].min()) / (
        (task_summary["average_time_sec"].max() - task_summary["average_time_sec"].min()) + 1e-9
    )
    help_scaled = task_summary["help_rate_percent"] / 100.0

    task_summary["difficulty_index"] = (
        0.5 * (success_penalty / 100.0) +
        0.3 * time_scaled +
        0.2 * help_scaled
    ).round(3)

    hardest_task = task_summary.sort_values("difficulty_index", ascending=False).iloc[0]["task"]
else:
    hardest_task = "N/A"

# PERCEPTION ANALYSIS
item_stats_rows = []

for col in likert_cols:
    if col in df.columns:
        item_stats_rows.append({
            "item": col,
            "mean": round(df[col].mean(), 3),
            "std": round(df[col].std(), 3),
            "median": round(df[col].median(), 3),
            "min": df[col].min(),
            "max": df[col].max(),
            "n_valid": int(df[col].notna().sum())
        })

item_stats = pd.DataFrame(item_stats_rows)

constructs = {
    "security_score": ["security_q1"],
    "privacy_score": ["privacy_q1", "privacy_q2"],
    "usability_score": ["usability_q1", "usability_q2", "usability_q3"],
    "accessibility_score": ["accessibility_q1"],
    "trust_score": ["trust_q1"],
    "adoption_score": ["adoption_q1"]
}

for score_name, cols in constructs.items():
    valid_cols = [c for c in cols if c in df.columns]
    if valid_cols:
        df[score_name] = df[valid_cols].mean(axis=1)

construct_rows = []
for score_name in constructs.keys():
    if score_name in df.columns:
        construct_rows.append({
            "construct": score_name,
            "mean": round(df[score_name].mean(), 3),
            "std": round(df[score_name].std(), 3),
            "median": round(df[score_name].median(), 3),
            "n_valid": int(df[score_name].notna().sum())
        })

construct_stats = pd.DataFrame(construct_rows)

# RELIABILITY (CRONBACH ALPHA)
def cronbach_alpha(dataframe):
    x = dataframe.dropna()
    if x.shape[1] < 2 or x.shape[0] < 2:
        return np.nan
    item_vars = x.var(axis=0, ddof=1)
    total_var = x.sum(axis=1).var(ddof=1)
    n_items = x.shape[1]
    if total_var == 0:
        return np.nan
    return (n_items / (n_items - 1)) * (1 - item_vars.sum() / total_var)

reliability_rows = []
for construct_name, cols in constructs.items():
    valid_cols = [c for c in cols if c in df.columns]
    if len(valid_cols) >= 2:
        alpha = cronbach_alpha(df[valid_cols])
        reliability_rows.append({
            "construct": construct_name,
            "items": ", ".join(valid_cols),
            "cronbach_alpha": round(alpha, 3) if not pd.isna(alpha) else np.nan
        })

reliability_df = pd.DataFrame(reliability_rows)

# DEMOGRAPHIC SUMMARY
demo_frames = []

for col in ["age_group", "role_group", "gender", "digital_skill", "blockchain_familiarity"]:
    if col in df.columns:
        temp = df[col].value_counts(dropna=False).reset_index()
        temp.columns = [col, "count"]
        temp["percent"] = round(temp["count"] / len(df) * 100, 2)
        temp["variable"] = col
        demo_frames.append(temp)

demographic_summary = pd.concat(demo_frames, ignore_index=True) if demo_frames else pd.DataFrame()

# GROUP COMPARISONS
group_rows = []

group_targets = ["blockchain_familiarity", "digital_skill", "role_group"]
score_targets = [c for c in constructs.keys() if c in df.columns]

for group_var in group_targets:
    if group_var in df.columns:
        grouped = df.groupby(group_var)[score_targets].mean(numeric_only=True).reset_index()
        grouped.insert(0, "group_variable", group_var)
        group_rows.append(grouped)

group_comparison = pd.concat(group_rows, ignore_index=True) if group_rows else pd.DataFrame()

# OPEN-ENDED THEMATIC CODING
def contains_any(text, keywords):
    text = str(text).lower()
    return any(k in text for k in keywords)

liked_themes = {
    "Privacy / selective disclosure": ["privacy", "selective", "share only", "disclosure", "minimum"],
    "Security / trust": ["secure", "security", "safe", "trust", "trusted"],
    "Ease of use / simplicity": ["easy", "simple", "clear", "understand", "user friendly", "friendly"],
    "Verification speed / efficiency": ["fast", "quick", "instant", "speed", "efficient"],
    "Professional design": ["design", "layout", "interface", "look", "professional"]
}

concern_themes = {
    "Usability / digital literacy": ["confusing", "difficult", "hard", "literacy", "learn", "technical"],
    "Security / misuse risk": ["hack", "security", "misuse", "breach", "attack", "unsafe"],
    "Privacy / data exposure": ["privacy", "data", "exposure", "leak", "personal"],
    "Access / inclusivity": ["access", "accessible", "ordinary users", "elderly", "not everyone", "inclusive"],
    "System reliability": ["bug", "error", "fail", "reliable", "reliability", "crash"]
}

improvement_themes = {
    "Simplify interface": ["simpler", "easy", "clearer", "less confusing", "better interface", "ui"],
    "Add guidance / instructions": ["instructions", "guide", "help", "tutorial", "steps"],
    "Strengthen security": ["security", "2fa", "authentication", "stronger", "safe"],
    "Improve accessibility": ["accessible", "ordinary users", "bigger text", "language", "inclusive"],
    "Performance / speed": ["faster", "speed", "performance", "quicker"]
}

def theme_count(series, theme_dict):
    rows = []
    for theme, keywords in theme_dict.items():
        count = series.fillna("").apply(lambda x: contains_any(x, keywords)).sum()
        rows.append({"theme": theme, "count": int(count), "percent": round(count / len(series) * 100, 2)})
    out = pd.DataFrame(rows).sort_values("count", ascending=False)
    return out

liked_theme_df = theme_count(df["liked_most"], liked_themes) if "liked_most" in df.columns else pd.DataFrame()
concern_theme_df = theme_count(df["biggest_concern"], concern_themes) if "biggest_concern" in df.columns else pd.DataFrame()
improvement_theme_df = theme_count(df["improvement_suggestion"], improvement_themes) if "improvement_suggestion" in df.columns else pd.DataFrame()

# SAVE CLEANED DATA
cleaned_file = os.path.join(OUTPUT_DIR, "cleaned_analysis_data.xlsx")
csv_file = os.path.join(OUTPUT_DIR, "cleaned_analysis_data.csv")
df.to_excel(cleaned_file, index=False)
df.to_csv(csv_file, index=False)

# SAVE TABLES
validation_report.to_csv(os.path.join(OUTPUT_DIR, "validation_report.csv"), index=False)
range_checks_df.to_csv(os.path.join(OUTPUT_DIR, "range_checks.csv"), index=False)
codebook_df.to_csv(os.path.join(OUTPUT_DIR, "final_codebook.csv"), index=False)
task_summary.to_csv(os.path.join(OUTPUT_DIR, "task_performance_summary.csv"), index=False)
item_stats.to_csv(os.path.join(OUTPUT_DIR, "likert_item_statistics.csv"), index=False)
construct_stats.to_csv(os.path.join(OUTPUT_DIR, "construct_statistics.csv"), index=False)
reliability_df.to_csv(os.path.join(OUTPUT_DIR, "reliability_statistics.csv"), index=False)
demographic_summary.to_csv(os.path.join(OUTPUT_DIR, "demographic_summary.csv"), index=False)
group_comparison.to_csv(os.path.join(OUTPUT_DIR, "group_comparison_means.csv"), index=False)
liked_theme_df.to_csv(os.path.join(OUTPUT_DIR, "liked_most_themes.csv"), index=False)
concern_theme_df.to_csv(os.path.join(OUTPUT_DIR, "biggest_concern_themes.csv"), index=False)
improvement_theme_df.to_csv(os.path.join(OUTPUT_DIR, "improvement_themes.csv"), index=False)

# Also save one Excel workbook with everything
with pd.ExcelWriter(os.path.join(OUTPUT_DIR, "analysis_tables.xlsx"), engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
    validation_report.to_excel(writer, sheet_name="Validation_Report", index=False)
    range_checks_df.to_excel(writer, sheet_name="Range_Checks", index=False)
    codebook_df.to_excel(writer, sheet_name="Codebook", index=False)
    task_summary.to_excel(writer, sheet_name="Task_Performance", index=False)
    item_stats.to_excel(writer, sheet_name="Item_Stats", index=False)
    construct_stats.to_excel(writer, sheet_name="Construct_Stats", index=False)
    reliability_df.to_excel(writer, sheet_name="Reliability", index=False)
    demographic_summary.to_excel(writer, sheet_name="Demographics", index=False)
    group_comparison.to_excel(writer, sheet_name="Group_Comparisons", index=False)
    liked_theme_df.to_excel(writer, sheet_name="Liked_Themes", index=False)
    concern_theme_df.to_excel(writer, sheet_name="Concern_Themes", index=False)
    improvement_theme_df.to_excel(writer, sheet_name="Improvement_Themes", index=False)

# CHARTS
def save_bar_chart(labels, values, title, ylabel, filename, rotation=0):
    plt.figure(figsize=(10, 6))
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotation)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()

# Task success rates
if not task_summary.empty:
    save_bar_chart(
        task_summary["task"],
        task_summary["success_rate_percent"],
        "Task Success Rates",
        "Success Rate (%)",
        "task_success_rates.png"
    )

    save_bar_chart(
        task_summary["task"],
        task_summary["average_time_sec"],
        "Average Task Completion Time",
        "Time (seconds)",
        "task_average_times.png"
    )

    save_bar_chart(
        task_summary["task"],
        task_summary["help_rate_percent"],
        "Task Help Rates",
        "Help Needed (%)",
        "task_help_rates.png"
    )

# Construct means
if not construct_stats.empty:
    save_bar_chart(
        construct_stats["construct"].str.replace("_score", "", regex=False),
        construct_stats["mean"],
        "Mean Construct Scores",
        "Mean Score (1-5)",
        "construct_means.png",
        rotation=20
    )

# Familiarity distribution
if "blockchain_familiarity" in df.columns:
    fam_counts = df["blockchain_familiarity"].value_counts()
    save_bar_chart(
        fam_counts.index.astype(str),
        fam_counts.values,
        "Blockchain Familiarity Distribution",
        "Count",
        "blockchain_familiarity_distribution.png"
    )

# Trust by familiarity
if "blockchain_familiarity" in df.columns and "trust_score" in df.columns:
    temp = df.groupby("blockchain_familiarity")["trust_score"].mean().dropna()
    save_bar_chart(
        temp.index.astype(str),
        temp.values,
        "Trust Score by Blockchain Familiarity",
        "Mean Trust Score",
        "trust_by_familiarity.png"
    )

# Accessibility by digital skill
if "digital_skill" in df.columns and "accessibility_score" in df.columns:
    temp = df.groupby("digital_skill")["accessibility_score"].mean().dropna()
    save_bar_chart(
        temp.index.astype(str),
        temp.values,
        "Accessibility Score by Digital Skill",
        "Mean Accessibility Score",
        "accessibility_by_digital_skill.png"
    )

# Thematic charts
if not liked_theme_df.empty:
    save_bar_chart(
        liked_theme_df["theme"],
        liked_theme_df["count"],
        "Themes in 'What Did You Like Most?'",
        "Count",
        "liked_most_themes.png",
        rotation=30
    )

if not concern_theme_df.empty:
    save_bar_chart(
        concern_theme_df["theme"],
        concern_theme_df["count"],
        "Themes in 'What Concerns Do You Still Have?'",
        "Count",
        "biggest_concern_themes.png",
        rotation=30
    )

if not improvement_theme_df.empty:
    save_bar_chart(
        improvement_theme_df["theme"],
        improvement_theme_df["count"],
        "Themes in 'What Would You Improve?'",
        "Count",
        "improvement_themes.png",
        rotation=30
    )

# INSIGHTS SUMMARY
summary_lines = []

summary_lines.append("ARTIFACT EVALUATION INSIGHTS SUMMARY")
summary_lines.append("=" * 50)
summary_lines.append(f"Number of participants analysed: {len(df)}")
summary_lines.append(f"Missing expected columns: {missing_expected if missing_expected else 'None'}")
summary_lines.append("")

if not task_summary.empty:
    summary_lines.append("TASK PERFORMANCE")
    for _, row in task_summary.iterrows():
        summary_lines.append(
            f"{row['task']}: success={row['success_rate_percent']}%, "
            f"avg_time={row['average_time_sec']} sec, "
            f"help={row['help_rate_percent']}%, "
            f"difficulty_index={row['difficulty_index']}"
        )
    summary_lines.append(f"Hardest task overall: {hardest_task}")
    summary_lines.append("")

if not construct_stats.empty:
    highest_construct = construct_stats.sort_values("mean", ascending=False).iloc[0]
    lowest_construct = construct_stats.sort_values("mean", ascending=True).iloc[0]

    summary_lines.append("PERCEPTION CONSTRUCTS")
    for _, row in construct_stats.iterrows():
        summary_lines.append(f"{row['construct']}: mean={row['mean']}, std={row['std']}")
    summary_lines.append(f"Highest-rated construct: {highest_construct['construct']} ({highest_construct['mean']})")
    summary_lines.append(f"Lowest-rated construct: {lowest_construct['construct']} ({lowest_construct['mean']})")
    summary_lines.append("")

if not liked_theme_df.empty:
    top_like = liked_theme_df.iloc[0]
    summary_lines.append(f"Top positive theme: {top_like['theme']} ({top_like['count']} mentions)")

if not concern_theme_df.empty:
    top_concern = concern_theme_df.iloc[0]
    summary_lines.append(f"Top concern theme: {top_concern['theme']} ({top_concern['count']} mentions)")

if not improvement_theme_df.empty:
    top_improve = improvement_theme_df.iloc[0]
    summary_lines.append(f"Top improvement theme: {top_improve['theme']} ({top_improve['count']} mentions)")

with open(os.path.join(OUTPUT_DIR, "insights_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))

print("Done. All outputs saved in:", OUTPUT_DIR)
print("Main files created:")
print("- cleaned_analysis_data.xlsx")
print("- analysis_tables.xlsx")
print("- validation_report.csv")
print("- task_performance_summary.csv")
print("- likert_item_statistics.csv")
print("- construct_statistics.csv")
print("- reliability_statistics.csv")
print("- demographic_summary.csv")
print("- group_comparison_means.csv")
print("- liked_most_themes.csv")
print("- biggest_concern_themes.csv")
print("- improvement_themes.csv")
print("- task_success_rates.png")
print("- task_average_times.png")
print("- task_help_rates.png")
print("- construct_means.png")
print("- blockchain_familiarity_distribution.png")
print("- trust_by_familiarity.png")
print("- accessibility_by_digital_skill.png")
print("- liked_most_themes.png")
print("- biggest_concern_themes.png")
print("- improvement_themes.png")
print("- insights_summary.txt")