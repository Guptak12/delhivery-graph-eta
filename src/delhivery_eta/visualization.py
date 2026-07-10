from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from delhivery_eta.io import ensure_dir


def plot_network_bottlenecks(
    graph: nx.DiGraph,
    hub_metrics: pd.DataFrame,
    delayed_corridors: pd.DataFrame,
    output_path: str | Path,
    top_n_hubs: int = 10,
    top_n_corridors: int = 30,
) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    top_hubs = set(hub_metrics.head(top_n_hubs)["facility"])
    top_corridor_pairs = set(
        delayed_corridors.head(top_n_corridors)[["source_center", "destination_center"]]
        .apply(tuple, axis=1)
        .tolist()
    )

    pos = nx.spring_layout(graph, seed=42, weight="trip_count", k=None)
    node_scores = hub_metrics.set_index("facility")["chokepoint_score"].to_dict()

    node_sizes = [
        120 + 1800 * float(node_scores.get(node, 0.0))
        for node in graph.nodes()
    ]
    node_colors = [
        "#c2410c" if node in top_hubs else "#2563eb"
        for node in graph.nodes()
    ]
    edge_colors = [
        "#dc2626" if (source, target) in top_corridor_pairs else "#94a3b8"
        for source, target in graph.edges()
    ]
    edge_widths = [
        2.2 if (source, target) in top_corridor_pairs else 0.6
        for source, target in graph.edges()
    ]

    plt.figure(figsize=(16, 11))
    nx.draw_networkx_edges(
        graph,
        pos,
        edge_color=edge_colors,
        width=edge_widths,
        alpha=0.45,
        arrows=True,
        arrowsize=8,
        connectionstyle="arc3,rad=0.05",
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        node_size=node_sizes,
        node_color=node_colors,
        alpha=0.88,
        linewidths=0.8,
        edgecolors="#f8fafc",
    )

    label_pos = {node: pos[node] for node in top_hubs if node in pos}
    nx.draw_networkx_labels(
        graph,
        label_pos,
        labels={node: str(node) for node in label_pos},
        font_size=8,
        font_weight="bold",
    )

    plt.title(
        "Delhivery Corridor Network: Bottleneck Hubs and Delayed Corridors",
        fontsize=15,
        fontweight="bold",
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()

    return output_path


def plot_top_corridors(delayed_corridors: pd.DataFrame, output_path: str | Path, top_n: int = 15) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    plot_df = delayed_corridors.head(top_n).sort_values(
        "sla_breach_contribution_pct",
        ascending=True,
    )

    plt.figure(figsize=(12, 8))
    plt.barh(
        plot_df["corridor_id"],
        plot_df["sla_breach_contribution_pct"] * 100,
        color="#dc2626",
        alpha=0.85,
    )
    plt.xlabel("Share of Positive Delay Minutes (%)")
    plt.ylabel("Corridor")
    plt.title("Top Chronically Delayed Corridors by SLA Breach Contribution")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()

    return output_path


def plot_top_hubs(hub_metrics: pd.DataFrame, output_path: str | Path, top_n: int = 15) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    plot_df = hub_metrics.head(top_n).sort_values("chokepoint_score", ascending=True)

    plt.figure(figsize=(12, 8))
    plt.barh(plot_df["facility"], plot_df["chokepoint_score"], color="#c2410c", alpha=0.85)
    plt.xlabel("Composite Chokepoint Score")
    plt.ylabel("Facility")
    plt.title("Top Chokepoint Hubs")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()

    return output_path
