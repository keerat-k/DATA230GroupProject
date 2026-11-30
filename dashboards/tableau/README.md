# What Makes a Steam Game Commercially Successful?

## Overview

This interactive tableau explores **95,787 released Steam games (1997–2025)** to find out which game attributes are linked to commercial success. We define a **hit** as a game with **50,000+ estimated owners**. Only **14.6%** of games (14,018 titles) reach that mark.

The dashboard compares hit rates across genre, price, Steam features, publisher experience, platform support and language support. Every chart is drawn against the **overall 14.6% baseline**, so comparison at a glance shows which groups do better or worse than average.

The findings also serve as exploratory analysis for a downstream **success classifier**. Each chart points to a candidate model feature and to issues such as class imbalance.

---

## ❓ Research Questions

| # | Question | Chart Type |
|---|----------|------------|
| Q1 | How are games distributed across owner tiers? | Horizontal bar chart |
| Q2 | Does a game's genre affect its chance of commercial success? | Bar chart + baseline reference line |
| Q3 | What is the "sweet spot" launch price? | Bar chart + baseline reference line |
| Q4 | What are the hit rates for games **with vs. without** a selected Steam feature? | Bar chart (parameter-driven) |
| Q5 | Which types of publishers have the highest hit rates? | Line chart (self-published vs. external) |
| Q6 | Does the selected breakdown (price, platforms, languages, publisher size) matter **within each genre**? | Heatmap (parameter-driven) |

> Q2, Q4, Q5 and Q6 make up the main dashboard. Q1 and Q3 are separate supporting worksheets in the workbook and mention on the report and presentation slides.

---

## 🚀 How to Open

1. Install [Tableau Desktop](https://www.tableau.com/products/desktop) or the free [Tableau Public](https://public.tableau.com/) app (version **2026.2** or later recommended).
2. Clone or download this repository.
3. Open **`Steam_Interactive_Dashboard.twbx`**. The packaged workbook already contains the data and background image, so nothing else is needed.
4. Go to the **Steam Performance Dashboard** tab and use the dropdowns or click a genre.

---

## 🗂️ Data

The workbook uses three cleaned CSV files, related on `AppID`:

| File | Grain | Rows | Description |
|------|-------|------|-------------|
| `steam_clean.csv` | One row per game | 95,787 | Price, platforms, languages, release date, publisher/developer, achievements, review counts, owner range, engineered flags (`self_published`, `is_free`, `is_early_access`, `success_50k`, etc.) |
| `steam_genres_long.csv` | One row per game–genre pair | ~272K | Long-format genre table, so multi-genre games count in each genre |
| `steam_tags_long.csv` | One row per game–tag pair | ~1.17M | Long-format user-tag table |

**Success definition:** `success_50k = 1` when a game's estimated owners are 50,000 or more.

---

## ⚠️ Limitations

- **Owner counts are estimates** reported in ranges, not exact sales figures.
- Games with several genres are **counted once in each genre**, so genre totals add up to more than the number of games.
- Games with an **unknown publisher** (526 titles) are excluded from the publisher-based views.
- The analysis shows **associations, not causes**. For example, multiplayer games may succeed because of budget or marketing, not the feature itself.

---

Built by Calvin Truong
