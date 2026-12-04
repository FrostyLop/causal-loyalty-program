import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# role -> (fill colour, border colour, title colour)
ROLE_COLORS = {
    "treatment":  ("#eeeefc", "#5b4db8", "#3b2f8f"),
    "outcome":    ("#eeeefc", "#5b4db8", "#3b2f8f"),
    "randomized": ("#e0f4ee", "#1d7a5f", "#0f5a43"),
    "other":      ("#f1efe8", "#8a8778", "#2b2a26"),
}

# node -> (role, subtitle). Anything not listed is drawn as "other" with no subtitle.
NODE_INFO = {
    "income":            ("other", "observed, before"),
    "deal_seeking":      ("other", "latent, before"),
    "store_region":      ("other", "observed, before"),
    "customer_baseline": ("other", "latent, before"),
    "pre_spend":         ("other", "observed, before"),
    "tier_invite":       ("other", "observed, before"),
    "adoption_month":    ("other", "observed, before"),
    "welcome_offer":     ("randomized", "randomized"),
    "enrolled":          ("treatment", "treatment"),
    "spend90":           ("outcome", "outcome"),
    "store_visits":      ("other", "observed, after"),
    "survey_responded":  ("other", "observed, after"),
}
LATENT = {"deal_seeking", "customer_baseline"}      # drawn with dashed borders


def _boundary_point(center, half_size, toward, pad=3):
    """Point where the line from `center` toward `toward` leaves a rectangle."""
    (cx, cy), (hw, hh), (tx, ty) = center, half_size, toward
    dx, dy = tx - cx, ty - cy
    if dx == 0 and dy == 0:
        return cx, cy
    scale = min(hw / abs(dx) if dx else float("inf"), hh / abs(dy) if dy else float("inf"))
    return cx + dx * scale + pad * dx / (dx**2 + dy**2) ** 0.5, \
           cy + dy * scale + pad * dy / (dx**2 + dy**2) ** 0.5


def plot_dag(g, pos, box=(152, 54), figsize=(9, 6.2), curved=None, caption=True, ax=None):
    """Draw a causal DAG in the style of the Phase 1 reference diagram.

    g       : networkx DiGraph
    pos     : {node: (x, y)} in pixel-like units; y grows DOWNWARD (like an image)
    box     : (width, height) of each node box in the same units
    curved  : optional {(parent, child): rad} to bend specific arrows
    """
    curved = curved or {}
    hw, hh = box[0] / 2, box[1] / 2
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # arrows first (so boxes sit on top of them)
    for u, v in g.edges():
        start = _boundary_point(pos[u], (hw, hh), pos[v])
        end = _boundary_point(pos[v], (hw, hh), pos[u], pad=4)
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=13, lw=1.2, color="#5a5a5a",
            connectionstyle=f"arc3,rad={curved.get((u, v), 0.0)}", shrinkA=0, shrinkB=0, zorder=1))

    # boxes and labels
    for n, (x, y) in pos.items():
        role, subtitle = NODE_INFO.get(n, ("other", ""))
        fill, edge, title = ROLE_COLORS[role]
        ax.add_patch(FancyBboxPatch(
            (x - hw, y - hh), 2 * hw, 2 * hh, boxstyle="round,pad=0,rounding_size=8",
            fc=fill, ec=edge, lw=1.6, ls="--" if n in LATENT else "-", zorder=2))
        ax.text(x, y - (7 if subtitle else 0), n, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=title, zorder=3)
        if subtitle:
            ax.text(x, y + 13, subtitle, ha="center", va="center", fontsize=8.5,
                    color="#5c5b55", zorder=3)

    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - hw - 20, max(xs) + hw + 20)
    ax.set_ylim(max(ys) + hh + (45 if caption else 20), min(ys) - hh - 20)   # y points down
    ax.set_aspect("equal"); ax.axis("off")
    if caption:
        ax.text(min(xs) - hw, max(ys) + hh + 32,
                "Purple: treatment and outcome. Teal: randomized. Dashed: unobserved.",
                fontsize=8.5, color="#5c5b55", va="center")
    return ax


# ---------------------------------------------------------------------------
# Layouts (x, y in pixel-like units, y points down)
# ---------------------------------------------------------------------------
REFERENCE_POS = {
    "income": (215, 55), "deal_seeking": (385, 55), "store_region": (553, 55),
    "welcome_offer": (95, 237), "enrolled": (283, 237), "spend90": (636, 237),
    "store_visits": (460, 350), "survey_responded": (460, 453),
}
EXTENDED_POS = {
    "customer_baseline": (95, 55), "income": (265, 55),
    "deal_seeking": (435, 55), "store_region": (605, 55),
    "pre_spend": (95, 165), "adoption_month": (780, 165),
    "tier_invite": (95, 250),
    "welcome_offer": (95, 340), "enrolled": (283, 340), "spend90": (640, 340),
    "store_visits": (460, 445), "survey_responded": (460, 545),
}