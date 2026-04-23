"""Nature style figure factory.

Produces composite panel PNGs at 7.09 inch width with labeled subplots
(a, b, c, ...) following the HW2 house style.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .config import CHECKPOINTS_DIR, FIGURES_DIR, STYLE
from .evaluate import load_history, load_model
from .tokenizer import load_tokenizer


def apply_nature_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [STYLE["font_family"], "Helvetica", "DejaVu Sans"],
            "font.size": STYLE["font_size"],
            "axes.titlesize": STYLE["title_size"],
            "axes.labelsize": STYLE["font_size"],
            "xtick.labelsize": STYLE["tick_size"],
            "ytick.labelsize": STYLE["tick_size"],
            "legend.fontsize": STYLE["legend_size"],
            "axes.linewidth": STYLE["axes_linewidth"],
            "xtick.major.width": STYLE["tick_width"],
            "ytick.major.width": STYLE["tick_width"],
            "xtick.major.size": STYLE["tick_length"],
            "ytick.major.size": STYLE["tick_length"],
            "lines.linewidth": STYLE["line_width"],
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 100,
            "savefig.dpi": STYLE["dpi_save"],
            "savefig.bbox": "tight",
        }
    )


def panel_label(ax, label: str, x: float = -0.12, y: float = 1.08) -> None:
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=8, fontweight="bold",
        va="top", ha="left",
        fontfamily="sans-serif",
    )


def _save(fig, name: str) -> Path:
    out = FIGURES_DIR / name
    fig.savefig(out, bbox_inches="tight", dpi=STYLE["dpi_save"])
    plt.close(fig)
    return out


def plot_loss_and_ppl(run_name: str, out_name: str = "fig1_training_curves.png") -> Path:
    apply_nature_style()
    h = load_history(run_name)
    steps = h["train_steps"]
    train_loss = h["train_loss_step"]
    epochs = np.arange(1, len(h["val_loss_epoch"]) + 1)
    steps_per_epoch = max(len(steps) // max(len(epochs), 1), 1)
    val_x = epochs * steps_per_epoch

    fig, axes = plt.subplots(1, 3, figsize=STYLE["figsize_1x3"])

    axes[0].plot(steps, train_loss, color=STYLE["colors"]["primary"], label="train")
    axes[0].plot(val_x, h["val_loss_epoch"], color=STYLE["colors"]["secondary"],
                 marker="o", markersize=3, linestyle="--", label="val")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross entropy loss")
    axes[0].legend(frameon=True, edgecolor="black", framealpha=0.9)
    panel_label(axes[0], "a")

    axes[1].plot(epochs, h["val_ppl_epoch"], color=STYLE["colors"]["accent_a"],
                 marker="o", markersize=3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation perplexity")
    axes[1].set_yscale("log")
    panel_label(axes[1], "b")

    axes[2].plot(epochs, h["epoch_time_sec"], color=STYLE["colors"]["accent_b"],
                 marker="s", markersize=3)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Wall time (s)")
    panel_label(axes[2], "c")

    plt.tight_layout()
    return _save(fig, out_name)


def _probe_token_labels(h: dict, max_tokens: int | None = None) -> list[str]:
    tok = load_tokenizer()
    ids = h["probe_tokens"]
    if max_tokens is not None:
        ids = ids[:max_tokens]
    return [tok.decode([i]) or f"[{i}]" for i in ids]


def plot_attention_per_head(
    run_name: str,
    epoch: int | None = None,
    out_name: str = "fig2_attention_per_head.png",
) -> Path:
    """Final epoch attention heatmaps for every layer and head."""
    apply_nature_style()
    h = load_history(run_name)
    ep_key = str(epoch) if epoch is not None else str(max(int(k) for k in h["attention_snapshots"]))
    snapshot = h["attention_snapshots"][ep_key]  # list of (heads, T, T)
    attn = [np.array(layer) for layer in snapshot]
    n_layers = len(attn)
    n_heads = attn[0].shape[0]
    labels = _probe_token_labels(h, max_tokens=attn[0].shape[-1])

    fig, axes = plt.subplots(
        n_layers, n_heads,
        figsize=(min(7.09, 1.5 * n_heads), 1.5 * n_layers),
        squeeze=False,
    )
    for l in range(n_layers):
        for k in range(n_heads):
            ax = axes[l, k]
            im = ax.imshow(attn[l][k], cmap=STYLE["cmap_attention"], vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
            if l == 0:
                ax.set_title(f"head {k}", fontsize=STYLE["title_size"], pad=3)
            if k == 0:
                ax.set_ylabel(f"layer {l}", fontsize=STYLE["font_size"])

    axes[0, 0].text(
        -0.35, 1.3, "a",
        transform=axes[0, 0].transAxes,
        fontsize=8, fontweight="bold",
        va="top", ha="left",
    )
    cbar = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02)
    cbar.set_label("Attention weight", rotation=270, labelpad=8)
    cbar.ax.tick_params(labelsize=STYLE["tick_size"])
    return _save(fig, out_name)


def plot_attention_evolution(
    run_name: str,
    layer: int = 0,
    head: int = 0,
    epoch_list: list[int] | None = None,
    out_name: str = "fig3_attention_evolution.png",
) -> Path:
    """Attention for one head across training epochs."""
    apply_nature_style()
    h = load_history(run_name)
    all_epochs = sorted(int(k) for k in h["attention_snapshots"])
    if epoch_list is None:
        if len(all_epochs) <= 4:
            epoch_list = all_epochs
        else:
            idx = np.linspace(0, len(all_epochs) - 1, 4).round().astype(int)
            epoch_list = [all_epochs[i] for i in idx]

    fig, axes = plt.subplots(1, len(epoch_list), figsize=STYLE["figsize_1x3"], squeeze=False)
    labels = _probe_token_labels(h)
    for ax, ep in zip(axes[0], epoch_list):
        mat = np.array(h["attention_snapshots"][str(ep)][layer])[head]
        im = ax.imshow(mat, cmap=STYLE["cmap_attention"], vmin=0, vmax=1)
        ax.set_title(f"epoch {ep}", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
    axes[0, 0].set_ylabel(f"L{layer} H{head}")
    panel_label(axes[0, 0], "a")
    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label("Attention weight", rotation=270, labelpad=8)
    cbar.ax.tick_params(labelsize=STYLE["tick_size"])
    return _save(fig, out_name)


def plot_attention_with_tokens(
    run_name: str,
    layer: int = 1,
    head: int = 0,
    epoch: int | None = None,
    out_name: str = "fig4_attention_tokens.png",
) -> Path:
    """Single high resolution attention matrix with decoded token labels."""
    apply_nature_style()
    h = load_history(run_name)
    ep_key = str(epoch) if epoch is not None else str(max(int(k) for k in h["attention_snapshots"]))
    mat = np.array(h["attention_snapshots"][ep_key][layer])[head]
    labels = _probe_token_labels(h, max_tokens=mat.shape[-1])

    fig, ax = plt.subplots(figsize=(5.0, 4.5))
    im = ax.imshow(mat, cmap=STYLE["cmap_attention"], vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=5)
    ax.set_yticklabels(labels, fontsize=5)
    ax.set_xlabel("Key position")
    ax.set_ylabel("Query position")
    ax.set_title(f"{run_name} | layer {layer} head {head} | epoch {ep_key}")
    for sp in ax.spines.values():
        sp.set_visible(True)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Attention weight", rotation=270, labelpad=8)
    cbar.ax.tick_params(labelsize=STYLE["tick_size"])
    return _save(fig, out_name)


def plot_ablation_comparison(
    run_names: list[str],
    labels: list[str],
    out_name: str = "fig5_ablation_posenc.png",
) -> Path:
    """Compare several runs side by side: loss curves and final perplexity."""
    apply_nature_style()
    fig, axes = plt.subplots(1, 2, figsize=STYLE["figsize_1x2"])
    palette = [
        STYLE["colors"]["primary"],
        STYLE["colors"]["secondary"],
        STYLE["colors"]["accent_a"],
        STYLE["colors"]["accent_b"],
    ]
    for run, label, color in zip(run_names, labels, palette):
        h = load_history(run)
        epochs = np.arange(1, len(h["val_loss_epoch"]) + 1)
        axes[0].plot(epochs, h["val_loss_epoch"], color=color, marker="o", markersize=3, label=label)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation cross entropy")
    axes[0].legend(frameon=True, edgecolor="black", framealpha=0.9)
    panel_label(axes[0], "a")

    final_ppl = [load_history(r)["val_ppl_epoch"][-1] for r in run_names]
    axes[1].bar(range(len(run_names)), final_ppl, color=palette[: len(run_names)], width=0.55)
    axes[1].set_xticks(range(len(run_names)))
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("Final validation perplexity")
    for i, v in enumerate(final_ppl):
        axes[1].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6)
    panel_label(axes[1], "b")

    plt.tight_layout()
    return _save(fig, out_name)


def plot_hparam_sweep(
    run_names: list[str],
    labels: list[str],
    out_name: str = "fig6_hparam_sweep.png",
) -> Path:
    return plot_ablation_comparison(run_names, labels, out_name=out_name)


def plot_attention_trajectory(
    run_name: str,
    out_name: str = "fig7_attention_trajectory.png",
) -> Path:
    """Entropy, distance, and diagonal mass per head across training epochs."""
    from .analysis import compute_attention_trajectory
    apply_nature_style()
    traj = compute_attention_trajectory(run_name)
    epochs = np.array(traj.epochs)
    n_layers = traj.entropy.shape[1]
    n_heads = traj.entropy.shape[2]

    fig, axes = plt.subplots(1, 3, figsize=STYLE["figsize_1x3"])
    layer_colors = [STYLE["colors"]["primary"], STYLE["colors"]["secondary"]]
    linestyles = ["-", "--", ":", "-."]

    for l in range(n_layers):
        for k in range(n_heads):
            axes[0].plot(
                epochs, traj.entropy[:, l, k],
                color=layer_colors[l % len(layer_colors)],
                linestyle=linestyles[k % len(linestyles)],
                linewidth=1.0, alpha=0.85,
            )
            axes[1].plot(
                epochs, traj.distance[:, l, k],
                color=layer_colors[l % len(layer_colors)],
                linestyle=linestyles[k % len(linestyles)],
                linewidth=1.0, alpha=0.85,
            )
            axes[2].plot(
                epochs, traj.diagonal[:, l, k],
                color=layer_colors[l % len(layer_colors)],
                linestyle=linestyles[k % len(linestyles)],
                linewidth=1.0, alpha=0.85,
            )

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Attention entropy (nats)")
    panel_label(axes[0], "a")

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean attention distance")
    panel_label(axes[1], "b")

    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Diagonal mass (width=1)")
    panel_label(axes[2], "c")

    # Build a compact legend: two color swatches for layer, four linestyles for head
    from matplotlib.lines import Line2D
    handles = []
    for l in range(n_layers):
        handles.append(Line2D([0], [0], color=layer_colors[l], lw=1.2, label=f"layer {l}"))
    for k in range(n_heads):
        handles.append(Line2D([0], [0], color="#555555", lw=1.2, linestyle=linestyles[k], label=f"head {k}"))
    axes[2].legend(handles=handles, frameon=True, edgecolor="black", framealpha=0.9,
                   loc="upper right", ncol=2, fontsize=5)

    plt.tight_layout()
    return _save(fig, out_name)


def plot_runtime_and_memory(
    profile: dict,
    memory: dict,
    out_name: str = "fig8_runtime_memory.png",
) -> Path:
    """Per step phase breakdown, forward component breakdown, and memory chart."""
    apply_nature_style()
    fig, axes = plt.subplots(1, 3, figsize=STYLE["figsize_1x3"])

    phases = profile["phase_ms"]
    phase_labels = ["dataload", "forward", "backward", "optim"]
    phase_values = [phases[k] for k in phase_labels]
    total = sum(phases[k] for k in ["forward", "backward", "optim"])
    palette = [
        STYLE["colors"]["neutral"],
        STYLE["colors"]["primary"],
        STYLE["colors"]["secondary"],
        STYLE["colors"]["accent_a"],
    ]
    axes[0].bar(range(len(phase_labels)), phase_values, color=palette, width=0.6)
    axes[0].set_xticks(range(len(phase_labels)))
    axes[0].set_xticklabels(phase_labels, rotation=20, ha="right")
    axes[0].set_ylabel("Time per step (ms)")
    for i, v in enumerate(phase_values):
        axes[0].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=5)
    axes[0].set_title(f"Step = {total:.1f} ms", pad=3)
    panel_label(axes[0], "a")

    comps = profile["component_ms_forward"]
    comp_labels = list(comps.keys())
    comp_values = [comps[k] for k in comp_labels]
    axes[1].barh(range(len(comp_labels)), comp_values, color=STYLE["colors"]["accent_a"])
    axes[1].set_yticks(range(len(comp_labels)))
    axes[1].set_yticklabels(comp_labels)
    axes[1].set_xlabel("Forward component (ms)")
    axes[1].invert_yaxis()
    panel_label(axes[1], "b")

    mem_labels = ["params", "grads", "AdamW", "activations"]
    mem_values = [
        memory["parameters_mb"],
        memory["gradients_mb"],
        memory["adamw_state_mb"],
        memory["activations_mb"],
    ]
    axes[2].bar(range(len(mem_labels)), mem_values,
                color=[STYLE["colors"]["primary"], STYLE["colors"]["secondary"],
                       STYLE["colors"]["accent_a"], STYLE["colors"]["accent_b"]],
                width=0.6)
    axes[2].set_xticks(range(len(mem_labels)))
    axes[2].set_xticklabels(mem_labels, rotation=20, ha="right")
    axes[2].set_ylabel("Memory (MB)")
    for i, v in enumerate(mem_values):
        axes[2].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=5)
    axes[2].set_title(f"Total = {memory['total_training_mb']:.1f} MB", pad=3)
    panel_label(axes[2], "c")

    plt.tight_layout()
    return _save(fig, out_name)


# =============================================================================
# Report grade composite figures (four 2x2 panels, one per rubric question)
# =============================================================================

REPORT_RUN_GROUPS = [
    ("baseline", "baseline",     "reference"),
    ("no_posenc", "no PE",       "PE ablation"),
    ("lr_1e4",   "lr 1e-4",      "learning rate"),
    ("lr_1e3",   "lr 1e-3",      "learning rate"),
    ("dmodel_64","d_model 64",   "model size"),
    ("seqlen_32","seq 32",       "context length"),
    ("seqlen_128","seq 128",     "context length"),
]

REPORT_GROUP_COLORS = {
    "reference":       STYLE["colors"]["primary"],
    "PE ablation":     STYLE["colors"]["secondary"],
    "learning rate":   STYLE["colors"]["accent_a"],
    "model size":      STYLE["colors"]["accent_b"],
    "context length":  STYLE["colors"]["neutral"],
}


def _panel_label_fig(fig, ax, label: str, dx: float = -0.02, dy: float = 0.02) -> None:
    """Absolute figure-level panel label for nested gridspec layouts."""
    bbox = ax.get_position()
    fig.text(bbox.x0 + dx, bbox.y1 + dy, label,
             fontsize=8, fontweight="bold",
             va="bottom", ha="left", fontfamily="sans-serif")


def plot_report_fig1(out_name: str = "fig1_training_and_sensitivity.png") -> Path:
    """Training dynamics and hyperparameter sensitivity."""
    apply_nature_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.09, 4.0))

    # --- a: baseline train vs val loss ---
    h = load_history("baseline")
    steps = h["train_steps"]
    train_loss = h["train_loss_step"]
    epochs = np.arange(1, len(h["val_loss_epoch"]) + 1)
    steps_per_epoch = max(len(steps) // max(len(epochs), 1), 1)
    val_x = epochs * steps_per_epoch

    ax = axes[0, 0]
    ax.plot(steps, train_loss, color=STYLE["colors"]["primary"], label="train", linewidth=0.9)
    ax.plot(val_x, h["val_loss_epoch"], color=STYLE["colors"]["secondary"],
            marker="o", markersize=2.5, linestyle="--", label="val", linewidth=0.9)
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross entropy")
    ax.legend(frameon=True, edgecolor="black", framealpha=0.9, loc="upper right")
    panel_label(ax, "a")

    # --- b: LR sweep val loss curves ---
    ax = axes[0, 1]
    lr_runs = [("lr_1e4", "1e-4"), ("baseline", "3e-4"), ("lr_1e3", "1e-3")]
    palette_b = [STYLE["colors"]["primary"], STYLE["colors"]["secondary"], STYLE["colors"]["accent_a"]]
    for (run, label), color in zip(lr_runs, palette_b):
        hh = load_history(run)
        eps = np.arange(1, len(hh["val_loss_epoch"]) + 1)
        ax.plot(eps, hh["val_loss_epoch"], color=color,
                marker="o", markersize=2.5, label=label, linewidth=0.9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation cross entropy")
    ax.legend(title="lr", frameon=True, edgecolor="black", framealpha=0.9, loc="upper right")
    panel_label(ax, "b")

    # --- c: final PPL across all runs ---
    ax = axes[1, 0]
    ppls = []
    for run, short, group in REPORT_RUN_GROUPS:
        ppls.append((short, load_history(run)["val_ppl_epoch"][-1], group))
    xs = np.arange(len(ppls))
    colors = [REPORT_GROUP_COLORS[g] for _, _, g in ppls]
    ax.bar(xs, [p for _, p, _ in ppls], color=colors, width=0.65, linewidth=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([s for s, _, _ in ppls], rotation=25, ha="right")
    ax.set_ylabel("Final validation perplexity")
    for xi, (_, ppl, _) in zip(xs, ppls):
        ax.text(xi, ppl, f"{ppl:.1f}", ha="center", va="bottom", fontsize=5)
    # Inline legend by color
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=REPORT_GROUP_COLORS[g], label=g)
               for g in ["reference", "PE ablation", "learning rate", "model size", "context length"]]
    ax.legend(handles=handles, frameon=True, edgecolor="black", framealpha=0.9,
              loc="upper left", fontsize=5, ncol=1)
    panel_label(ax, "c")

    # --- d: steps vs PPL scatter ---
    ax = axes[1, 1]
    for run, short, group in REPORT_RUN_GROUPS:
        hh = load_history(run)
        cfg = hh["config"]
        total_steps = len(hh["train_loss_step"]) * cfg["log_every"]
        ax.scatter(
            total_steps, hh["val_ppl_epoch"][-1],
            s=35 if cfg["d_model"] == 128 else 18,
            color=REPORT_GROUP_COLORS[group],
            edgecolor="black", linewidth=0.5,
            zorder=3,
        )
        ax.annotate(short, (total_steps, hh["val_ppl_epoch"][-1]),
                    xytext=(4, 2), textcoords="offset points", fontsize=5)
    ax.set_xlabel("Total optimizer steps")
    ax.set_ylabel("Final validation perplexity")
    ax.set_xscale("log")
    panel_label(ax, "d")

    plt.tight_layout()
    return _save(fig, out_name)


def _decode_probe_labels(h: dict, max_tokens: int | None = None) -> list[str]:
    tok = load_tokenizer()
    ids = h["probe_tokens"]
    if max_tokens is not None:
        ids = ids[:max_tokens]
    return [tok.decode([i]) or f"[{i}]" for i in ids]


def plot_report_fig2(out_name: str = "fig2_attention_structure.png") -> Path:
    """Attention structure at convergence."""
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from .analysis import attention_entropy, average_attention_distance, diagonal_mass

    apply_nature_style()
    fig = plt.figure(figsize=(7.09, 4.8))
    outer = GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.35)

    h = load_history("baseline")
    final_epoch = max(int(k) for k in h["attention_snapshots"])
    snap = h["attention_snapshots"][str(final_epoch)]
    attn_by_layer = [np.array(layer) for layer in snap]
    n_layers = len(attn_by_layer)
    n_heads = attn_by_layer[0].shape[0]

    # --- a: 2x4 grid of mini heatmaps ---
    inner_a = GridSpecFromSubplotSpec(n_layers, n_heads, subplot_spec=outer[0, 0],
                                       hspace=0.15, wspace=0.15)
    first_ax = None
    for l in range(n_layers):
        for k in range(n_heads):
            ax_cell = fig.add_subplot(inner_a[l, k])
            if first_ax is None:
                first_ax = ax_cell
            ax_cell.imshow(attn_by_layer[l][k], cmap=STYLE["cmap_attention"], vmin=0, vmax=1)
            ax_cell.set_xticks([])
            ax_cell.set_yticks([])
            for sp in ax_cell.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.3)
            if l == 0:
                ax_cell.set_title(f"H{k}", fontsize=6, pad=2)
            if k == 0:
                ax_cell.set_ylabel(f"L{l}", fontsize=6)
    _panel_label_fig(fig, first_ax, "a", dx=-0.04, dy=0.01)

    # --- b: L0H1 token labeled heatmap (previous token head) ---
    ax_b = fig.add_subplot(outer[0, 1])
    _single_token_heatmap(ax_b, attn_by_layer, layer=0, head=1,
                          labels=_decode_probe_labels(h, attn_by_layer[0].shape[-1]),
                          title="L0 H1 (previous token)")
    _panel_label_fig(fig, ax_b, "b")

    # --- c: L1H0 token labeled heatmap (punctuation anchor) ---
    ax_c = fig.add_subplot(outer[1, 0])
    _single_token_heatmap(ax_c, attn_by_layer, layer=1, head=0,
                          labels=_decode_probe_labels(h, attn_by_layer[0].shape[-1]),
                          title="L1 H0 (punctuation anchor)")
    _panel_label_fig(fig, ax_c, "c")

    # --- d: distance vs entropy scatter ---
    ax_d = fig.add_subplot(outer[1, 1])
    ent_all, dist_all, diag_all = [], [], []
    for l in range(n_layers):
        ent_all.append(attention_entropy(attn_by_layer[l]).mean(axis=1))
        dist_all.append(average_attention_distance(attn_by_layer[l]))
        diag_all.append(diagonal_mass(attn_by_layer[l], width=1))
    layer_colors = [STYLE["colors"]["primary"], STYLE["colors"]["secondary"]]
    for l in range(n_layers):
        for k in range(n_heads):
            ax_d.scatter(
                dist_all[l][k], ent_all[l][k],
                s=20 + 120 * diag_all[l][k],
                color=layer_colors[l], edgecolor="black", linewidth=0.5,
                alpha=0.9, zorder=3,
            )
            ax_d.annotate(f"L{l}H{k}", (dist_all[l][k], ent_all[l][k]),
                          xytext=(3, 2), textcoords="offset points", fontsize=5)
    ax_d.set_xlabel("Mean attention distance")
    ax_d.set_ylabel("Entropy (nats)")
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=layer_colors[l],
               markeredgecolor="black", markersize=5, label=f"layer {l}")
        for l in range(n_layers)
    ]
    ax_d.legend(handles=legend_handles, frameon=True, edgecolor="black", framealpha=0.9,
                loc="lower right", fontsize=5)
    _panel_label_fig(fig, ax_d, "d")

    return _save(fig, out_name)


def _single_token_heatmap(ax, attn_by_layer, layer: int, head: int, labels, title: str):
    mat = attn_by_layer[layer][head]
    im = ax.imshow(mat, cmap=STYLE["cmap_attention"], vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=4.2)
    ax.set_yticklabels(labels, fontsize=4.2)
    ax.set_xlabel("Key position", fontsize=6)
    ax.set_ylabel("Query position", fontsize=6)
    ax.set_title(title, fontsize=7, pad=3)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.3)
    cbar = plt.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("attn", rotation=270, labelpad=6, fontsize=5)
    cbar.ax.tick_params(labelsize=4)


def plot_report_fig3(out_name: str = "fig3_evolution_and_pe.png") -> Path:
    """Attention evolution across epochs and the role of positional encoding."""
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from .analysis import compute_attention_trajectory

    apply_nature_style()
    fig = plt.figure(figsize=(7.09, 4.2))
    outer = GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.35)

    traj_base = compute_attention_trajectory("baseline")
    traj_nope = compute_attention_trajectory("no_posenc")
    epochs = np.array(traj_base.epochs)

    layer_colors = [STYLE["colors"]["primary"], STYLE["colors"]["secondary"]]
    linestyles = ["-", "--", ":", "-."]

    # --- a: entropy trajectory, baseline solid + noPE dashed ---
    ax_a = fig.add_subplot(outer[0, 0])
    for l in range(traj_base.entropy.shape[1]):
        for k in range(traj_base.entropy.shape[2]):
            ax_a.plot(epochs, traj_base.entropy[:, l, k],
                      color=layer_colors[l], linestyle=linestyles[k],
                      linewidth=0.9, alpha=0.9)
            ax_a.plot(epochs, traj_nope.entropy[:, l, k],
                      color=layer_colors[l], linestyle=linestyles[k],
                      linewidth=0.7, alpha=0.4)
    ax_a.set_xlabel("Epoch")
    ax_a.set_ylabel("Attention entropy (nats)")
    panel_label(ax_a, "a")

    # --- b: attention distance trajectory ---
    ax_b = fig.add_subplot(outer[0, 1])
    for l in range(traj_base.distance.shape[1]):
        for k in range(traj_base.distance.shape[2]):
            ax_b.plot(epochs, traj_base.distance[:, l, k],
                      color=layer_colors[l], linestyle=linestyles[k],
                      linewidth=0.9, alpha=0.9)
            ax_b.plot(epochs, traj_nope.distance[:, l, k],
                      color=layer_colors[l], linestyle=linestyles[k],
                      linewidth=0.7, alpha=0.4)
    ax_b.set_xlabel("Epoch")
    ax_b.set_ylabel("Mean attention distance")
    # Combined legend: layer color + baseline/noPE by alpha
    from matplotlib.lines import Line2D
    hh = [
        Line2D([0], [0], color=layer_colors[0], lw=1.1, label="layer 0"),
        Line2D([0], [0], color=layer_colors[1], lw=1.1, label="layer 1"),
        Line2D([0], [0], color="#888888", lw=1.1, label="baseline"),
        Line2D([0], [0], color="#888888", lw=0.7, alpha=0.4, label="no PE"),
    ]
    ax_b.legend(handles=hh, frameon=True, edgecolor="black", framealpha=0.9,
                loc="upper right", fontsize=5, ncol=2)
    panel_label(ax_b, "b")

    # --- c: final epoch distance vs entropy, baseline and noPE ---
    ax_c = fig.add_subplot(outer[1, 0])
    for l in range(traj_base.distance.shape[1]):
        for k in range(traj_base.distance.shape[2]):
            ax_c.scatter(
                traj_base.distance[-1, l, k], traj_base.entropy[-1, l, k],
                marker="o", s=35, color=layer_colors[l],
                edgecolor="black", linewidth=0.5, zorder=3,
            )
            ax_c.scatter(
                traj_nope.distance[-1, l, k], traj_nope.entropy[-1, l, k],
                marker="^", s=35, facecolor="none",
                edgecolor=layer_colors[l], linewidth=1.0, zorder=3,
            )
    ax_c.set_xlabel("Mean attention distance (final epoch)")
    ax_c.set_ylabel("Entropy (final epoch)")
    from matplotlib.lines import Line2D
    ll = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#888888",
               markeredgecolor="black", markersize=5, label="baseline"),
        Line2D([0], [0], marker="^", color="w", markeredgecolor="#888888",
               markerfacecolor="none", markersize=5, label="no PE"),
    ]
    ax_c.legend(handles=ll, frameon=True, edgecolor="black", framealpha=0.9,
                loc="upper left", fontsize=5)
    panel_label(ax_c, "c")

    # --- d: paired heatmap L0H1 baseline vs L0H1 noPE at epoch 15 ---
    inner_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], wspace=0.35)
    base_snap = load_history("baseline")["attention_snapshots"]
    nope_snap = load_history("no_posenc")["attention_snapshots"]
    base_ep = max(int(k) for k in base_snap)
    nope_ep = max(int(k) for k in nope_snap)
    m_base = np.array(base_snap[str(base_ep)][0])[1]  # layer 0, head 1
    m_nope = np.array(nope_snap[str(nope_ep)][0])[1]
    ax_d_left = fig.add_subplot(inner_d[0, 0])
    ax_d_right = fig.add_subplot(inner_d[0, 1])
    for ax_d, mat, title in [(ax_d_left, m_base, "baseline"),
                              (ax_d_right, m_nope, "no PE")]:
        ax_d.imshow(mat, cmap=STYLE["cmap_attention"], vmin=0, vmax=1)
        ax_d.set_xticks([])
        ax_d.set_yticks([])
        ax_d.set_title(title, fontsize=6, pad=2)
        for sp in ax_d.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.3)
    _panel_label_fig(fig, ax_d_left, "d", dx=-0.02, dy=0.01)

    return _save(fig, out_name)


def plot_report_fig4(profile: dict, memory: dict,
                     out_name: str = "fig4_runtime_memory.png") -> Path:
    """Runtime and memory footprint."""
    apply_nature_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.09, 4.0))

    # --- a: phase breakdown (vertical bar) ---
    ax = axes[0, 0]
    phases = profile["phase_ms"]
    phase_labels = ["dataload", "forward", "backward", "optim"]
    phase_values = [phases[k] for k in phase_labels]
    palette = [STYLE["colors"]["neutral"], STYLE["colors"]["primary"],
               STYLE["colors"]["secondary"], STYLE["colors"]["accent_a"]]
    ax.bar(range(len(phase_labels)), phase_values, color=palette, width=0.6, linewidth=0)
    ax.set_xticks(range(len(phase_labels)))
    ax.set_xticklabels(phase_labels, rotation=20, ha="right")
    ax.set_ylabel("Time per step (ms)")
    for i, v in enumerate(phase_values):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=5)
    ax.set_title(f"Step = {sum(phase_values):.1f} ms", fontsize=7, pad=3)
    panel_label(ax, "a")

    # --- b: forward component breakdown (horizontal bar) ---
    ax = axes[0, 1]
    comps = profile["component_ms_forward"]
    comp_order = ["embedding", "block0_attn", "block0_ffn",
                  "block1_attn", "block1_ffn", "head"]
    comp_values = [comps[k] for k in comp_order]
    comp_colors = [STYLE["colors"]["neutral"] if "emb" in n or "head" in n
                   else STYLE["colors"]["primary"] if "attn" in n
                   else STYLE["colors"]["accent_b"] for n in comp_order]
    ax.barh(range(len(comp_order)), comp_values, color=comp_colors, linewidth=0)
    ax.set_yticks(range(len(comp_order)))
    ax.set_yticklabels(comp_order, fontsize=6)
    ax.set_xlabel("Forward component (ms)")
    ax.invert_yaxis()
    for i, v in enumerate(comp_values):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=5)
    panel_label(ax, "b")

    # --- c: memory breakdown (stacked single row horizontal bar) ---
    ax = axes[1, 0]
    mem_keys = ["parameters_mb", "gradients_mb", "adamw_state_mb", "activations_mb"]
    mem_labels = ["params", "grads", "AdamW", "activations"]
    mem_values = [memory[k] for k in mem_keys]
    mem_colors = [STYLE["colors"]["primary"], STYLE["colors"]["secondary"],
                  STYLE["colors"]["accent_a"], STYLE["colors"]["accent_b"]]
    left = 0.0
    for val, lab, col in zip(mem_values, mem_labels, mem_colors):
        ax.barh(0, val, left=left, color=col, label=f"{lab} ({val:.1f})", height=0.6)
        left += val
    ax.set_yticks([])
    ax.set_xlabel("Memory (MB)")
    ax.set_xlim(0, sum(mem_values) * 1.02)
    ax.legend(frameon=True, edgecolor="black", framealpha=0.9,
              loc="upper center", bbox_to_anchor=(0.5, -0.35),
              ncol=4, fontsize=5)
    ax.set_title(f"Total = {sum(mem_values):.1f} MB", fontsize=7, pad=3)
    panel_label(ax, "c")

    # --- d: attention memory vs sequence length (measured + extrapolated) ---
    ax = axes[1, 1]
    n_layers = 2
    n_heads = 4
    batch = 64
    bytes_per = 4
    def attn_mb(T):
        return batch * n_heads * T * T * bytes_per * n_layers / 1024**2
    T_measured = np.array([32, 64, 128])
    mb_measured = np.array([attn_mb(T) for T in T_measured])
    T_extrap = np.array([32, 64, 128, 256, 512, 1024])
    mb_extrap = np.array([attn_mb(T) for T in T_extrap])
    ax.plot(T_extrap, mb_extrap, color=STYLE["colors"]["accent_b"],
            linestyle="--", linewidth=0.9, label="O(T²) extrapolation")
    ax.scatter(T_measured, mb_measured, color=STYLE["colors"]["primary"],
               edgecolor="black", linewidth=0.5, s=30, zorder=3, label="trained")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Sequence length")
    ax.set_ylabel("Attention scores (MB)")
    ax.set_xticks(T_extrap)
    ax.set_xticklabels([str(t) for t in T_extrap], fontsize=5)
    ax.legend(frameon=True, edgecolor="black", framealpha=0.9,
              loc="upper left", fontsize=5)
    panel_label(ax, "d")

    plt.tight_layout()
    return _save(fig, out_name)


if __name__ == "__main__":
    plot_report_fig1()
    plot_report_fig2()
    plot_report_fig3()
