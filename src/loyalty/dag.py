import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

LATENT = {"deal_seeking", "customer_baseline"}

CROSS_SECTION_EDGES = [
    # ---- Phase 1 reference DAG ----
    ("income", "enrolled"), ("income", "spend90"),
    ("deal_seeking", "enrolled"), ("deal_seeking", "spend90"),
    ("store_region", "enrolled"), ("store_region", "spend90"),
    ("welcome_offer", "enrolled"),                       # no arrow to spend90
    ("enrolled", "spend90"),
    ("enrolled", "store_visits"), ("store_visits", "spend90"),
    ("enrolled", "survey_responded"), ("spend90", "survey_responded"),
    # ---- Phase 2 extensions ----
    ("customer_baseline", "pre_spend"), ("customer_baseline", "spend90"),
    ("income", "pre_spend"), ("deal_seeking", "pre_spend"),
    ("store_region", "pre_spend"),
    ("pre_spend", "tier_invite"), ("tier_invite", "enrolled"),
    ("store_region", "adoption_month"),
    ("adoption_month", "spend90"), ("adoption_month", "pre_spend"),  # calendar trend
]

PANEL_EXTRA_EDGES = [
    ("month", "spend_t"), ("month", "post_t"),
    ("adoption_month", "post_t"),
    ("enrolled", "treated_t"), ("post_t", "treated_t"),
    ("treated_t", "spend_t"),
    ("customer_baseline", "spend_t"),
    ("income", "spend_t"), ("deal_seeking", "spend_t"),
    ("store_region", "spend_t"),
]


def build_dag(panel: bool = False) -> nx.DiGraph:
    g = nx.DiGraph(CROSS_SECTION_EDGES + (PANEL_EXTRA_EDGES if panel else []))
    assert nx.is_directed_acyclic_graph(g), "DAG has a cycle"
    nx.set_node_attributes(g, {n: (n in LATENT) for n in g}, "latent")
    return g


def backdoor_paths(g: nx.DiGraph, treatment: str, outcome: str):
    """All simple paths from treatment to outcome (ignoring edge direction)
    whose first edge points INTO the treatment."""
    skeleton = g.to_undirected()
    return [path for path in nx.all_simple_paths(skeleton, treatment, outcome)
            if g.has_edge(path[1], treatment)]


def path_is_blocked(g: nx.DiGraph, path: list[str], adjust: set[str]) -> bool:
    """d-separation rule for one path given the conditioning set ``adjust``."""
    for i in range(1, len(path) - 1):
        prev, node, nxt = path[i - 1], path[i], path[i + 1]
        collider = g.has_edge(prev, node) and g.has_edge(nxt, node)
        if collider:
            opened = node in adjust or any(d in adjust for d in nx.descendants(g, node))
            if not opened:
                return True          # an unconditioned collider blocks the path
        elif node in adjust:
            return True              # a conditioned chain/fork node blocks the path
    return False


def open_backdoor_paths(g: nx.DiGraph, treatment: str, outcome: str,
                        adjust: set[str] | None = None):
    adjust = set(adjust or ())
    return [p for p in backdoor_paths(g, treatment, outcome)
            if not path_is_blocked(g, p, adjust)]


def backdoor_satisfied(g: nx.DiGraph, treatment: str, outcome: str, adjust: set[str]) -> bool:
    """Cross-check with networkx: delete arrows OUT of the treatment, then ask
    whether treatment and outcome are d-separated given ``adjust``."""
    g2 = g.copy()
    g2.remove_edges_from(list(g2.out_edges(treatment)))
    return nx.is_d_separator(g2, {treatment}, {outcome}, set(adjust))




# Visual version of the DAG for reference.
# --- Styles: (fill, edge, title text, subtitle text) ---------------------------------
STYLES = {
    "neutral": ("#F1EFE8", "#888780", "#2C2C2A", "#5F5E5A"),
    "treat_outcome": ("#EEEDFE", "#534AB7", "#3C3489", "#534AB7"),
    "randomized": ("#E1F5EE", "#0F6E56", "#085041", "#0F6E56"),
}
ARROW_COLOR = "#5F5E5A"

# --- Boxes: name -> (subtitle, x, y, width, height, style, dashed) -------------------
BOXES = {
    "income":           ("observed, before", 130, 30, 120, 48, "neutral", False),
    "deal_seeking":     ("latent, before",   280, 30, 120, 48, "neutral", True),
    "store_region":     ("observed, before", 430, 30, 120, 48, "neutral", False),
    "welcome_offer":    ("randomized",        30, 190, 110, 48, "randomized", False),
    "enrolled":         ("treatment",        190, 190, 120, 48, "treat_outcome", False),
    "spend90":          ("outcome",          500, 190, 120, 48, "treat_outcome", False),
    "store_visits":     ("observed, after",  340, 290, 130, 48, "neutral", False),
    "survey_responded": ("observed, after",  340, 380, 130, 48, "neutral", False),
}

# --- Edges: (source, target, start_xy, end_xy) ---------------------------------------
EDGES = [
    ("income", "enrolled", (190, 82), (210, 186)),
    ("income", "spend90", (210, 82), (520, 186)),
    ("deal_seeking", "enrolled", (330, 82), (250, 186)),
    ("deal_seeking", "spend90", (350, 82), (560, 186)),
    ("store_region", "enrolled", (480, 82), (290, 186)),
    ("store_region", "spend90", (500, 82), (600, 186)),
    ("welcome_offer", "enrolled", (142, 214), (188, 214)),
    ("enrolled", "spend90", (312, 214), (498, 214)),
    ("enrolled", "store_visits", (285, 242), (338, 308)),
    ("store_visits", "spend90", (472, 308), (528, 242)),
    ("enrolled", "survey_responded", (262, 242), (338, 400)),
    ("spend90", "survey_responded", (585, 242), (472, 400)),
]

LEGEND = "Purple: treatment and outcome. Teal: randomized. Dashed: unobserved."


def draw_reference_dag(ax=None):
    """Draw the reference DAG. Returns (fig, ax)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))
    else:
        fig = ax.figure

    ax.set_xlim(0, 680)
    ax.set_ylim(470, 0)  # flip y so (0, 0) is top-left, like SVG
    ax.set_aspect("equal")
    ax.axis("off")

    # Arrows first so boxes sit on top of any line ends
    for _src, _dst, start, end in EDGES:
        ax.add_patch(
            FancyArrowPatch(
                start, end,
                arrowstyle="-|>", mutation_scale=11,
                color=ARROW_COLOR, linewidth=1.1,
                shrinkA=0, shrinkB=0, zorder=1,
            )
        )

    for name, (subtitle, x, y, w, h, style, dashed) in BOXES.items():
        fill, edge, title_c, sub_c = STYLES[style]
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0,rounding_size=6",
                facecolor=fill, edgecolor=edge, linewidth=1.2,
                linestyle=(0, (4, 3)) if dashed else "-",
                zorder=2,
            )
        )
        cx = x + w / 2
        ax.text(cx, y + 18, name, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=title_c, zorder=3)
        ax.text(cx, y + 35, subtitle, ha="center", va="center",
                fontsize=8.5, color=sub_c, zorder=3)

    ax.text(30, 456, LEGEND, ha="left", va="center", fontsize=8.5, color="#5F5E5A")

    plt.show()
    return fig, ax