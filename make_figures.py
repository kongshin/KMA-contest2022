"""Draw the result chart of the README. The numbers are those of the submission."""

import matplotlib.pyplot as plt

BLUE, GREY, INK = "#0072B2", "#B8C4CE", "#1F2933"
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "savefig.dpi": 200, "savefig.facecolor": "white",
})

UV = {"Random forest": 2.180233, "XGBoost": 0.728071, "LightGBM": 0.615103}
VASCULAR = {"Gradient boosting": 18, "XGBoost": 18, "LightGBM": 13, "Weighted ensemble": 12}


def bars(ax, scores, title, label, fmt):
    colors = [GREY] * (len(scores) - 1) + [BLUE]
    drawn = ax.barh(list(scores), list(scores.values()), color=colors, height=0.62)
    ax.bar_label(drawn, fmt=fmt, padding=4, color=INK, fontweight="bold")
    ax.set(title=title, xlabel=label)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=0.14)


fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), layout="constrained")
bars(axes[0], UV, "UV index, June 2022", "RMSE (lower is better)", "{:.3f}")
bars(axes[1], VASCULAR, "Vascular disease cases, 2016", "Leaderboard rank (lower is better)", "{:.0f}")
fig.savefig("assets/results.png")
