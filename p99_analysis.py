import json
import os
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_p99_focused_dashboard(
    results_file: str = "benchmark_results.json",
    output_file: str = "p99_dashboard.html",
):
    """Create a dashboard focused specifically on P99 analysis"""

    # Load results
    with open(results_file, "r") as f:
        results = json.load(f)

    df = pd.DataFrame(results)
    success_df = df[df["status"] == "success"].copy()

    if success_df.empty:
        print("No successful requests found!")
        return

    # Calculate P99 and other percentiles by resource
    resources = success_df["resource"].unique()
    percentiles = [50, 75, 90, 95, 99, 99.9]

    percentile_data = []
    for resource in resources:
        resource_data = success_df[success_df["resource"] == resource][
            "response_time_ms"
        ]
        for p in percentiles:
            percentile_data.append(
                {
                    "Resource": resource,
                    "Percentile": p,
                    "Value": np.percentile(resource_data, p),
                }
            )

    percentile_df = pd.DataFrame(percentile_data)

    # Create focused P99 dashboard
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "P99 Comparison",
            "Percentile Ladder",
            "P99 vs Other Percentiles",
            "Tail Latency Analysis (P95-P99.9)",
        ],
    )

    colors = ["#1f77b4", "#ff7f0e"]

    # 1. P99 Comparison Bar Chart
    p99_data = percentile_df[percentile_df["Percentile"] == 99]
    fig.add_trace(
        go.Bar(
            x=p99_data["Resource"],
            y=p99_data["Value"],
            name="P99 Response Time",
            marker_color=colors,
            text=[f"{val:.1f}ms" for val in p99_data["Value"]],
            textposition="auto",
        ),
        row=1,
        col=1,
    )

    # 2. Percentile Ladder
    for i, resource in enumerate(resources):
        resource_perc = percentile_df[percentile_df["Resource"] == resource]
        fig.add_trace(
            go.Scatter(
                x=resource_perc["Percentile"],
                y=resource_perc["Value"],
                mode="lines+markers",
                name=f"{resource} - Percentiles",
                line=dict(color=colors[i], width=3),
                marker=dict(size=8),
            ),
            row=1,
            col=2,
        )

    # 3. P99 vs Other Percentiles
    comparison_percentiles = [50, 95, 99]
    comparison_data = percentile_df[
        percentile_df["Percentile"].isin(comparison_percentiles)
    ]

    for percentile in comparison_percentiles:
        perc_data = comparison_data[comparison_data["Percentile"] == percentile]
        fig.add_trace(
            go.Bar(
                x=perc_data["Resource"],
                y=perc_data["Value"],
                name=f"P{int(percentile)}",
                text=[f"{val:.1f}ms" for val in perc_data["Value"]],
                textposition="auto",
            ),
            row=2,
            col=1,
        )

    # 4. Tail Latency Analysis (P95-P99.9)
    tail_percentiles = [95, 96, 97, 98, 99, 99.5, 99.9]
    tail_data = []

    for resource in resources:
        resource_data = success_df[success_df["resource"] == resource][
            "response_time_ms"
        ]
        for p in tail_percentiles:
            tail_data.append(
                {
                    "Resource": resource,
                    "Percentile": p,
                    "Value": np.percentile(resource_data, p),
                }
            )

    tail_df = pd.DataFrame(tail_data)

    for i, resource in enumerate(resources):
        resource_tail = tail_df[tail_df["Resource"] == resource]
        fig.add_trace(
            go.Scatter(
                x=resource_tail["Percentile"],
                y=resource_tail["Value"],
                mode="lines+markers",
                name=f"{resource} - Tail Latency",
                line=dict(color=colors[i], width=2),
                marker=dict(size=6),
            ),
            row=2,
            col=2,
        )

    # Update layout
    fig.update_layout(
        height=800,
        title_text=f"P99 Performance Analysis - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        title_x=0.5,
        showlegend=True,
        template="plotly_white",
    )

    # Update axes
    fig.update_xaxes(title_text="Resource", row=1, col=1)
    fig.update_yaxes(title_text="P99 Response Time (ms)", row=1, col=1)

    fig.update_xaxes(title_text="Percentile", row=1, col=2)
    fig.update_yaxes(title_text="Response Time (ms)", row=1, col=2)

    fig.update_xaxes(title_text="Resource", row=2, col=1)
    fig.update_yaxes(title_text="Response Time (ms)", row=2, col=1)

    fig.update_xaxes(title_text="Percentile", row=2, col=2)
    fig.update_yaxes(title_text="Response Time (ms)", row=2, col=2)

    # Add P99 summary
    p99_summary = generate_p99_summary(success_df)
    fig.add_annotation(
        text=p99_summary,
        xref="paper",
        yref="paper",
        x=0.02,
        y=0.98,
        showarrow=False,
        font=dict(size=12, family="monospace"),
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor="black",
        borderwidth=1,
    )

    # Save the dashboard (overwrite if exists)
    if os.path.exists(output_file):
        os.remove(output_file)

    fig.write_html(output_file, config={"displayModeBar": True})
    print(f"P99-focused dashboard saved to {output_file}")


def generate_p99_summary(df: pd.DataFrame) -> str:
    """Generate P99-focused summary"""
    summary = ""

    for resource in df["resource"].unique():
        resource_data = df[df["resource"] == resource]["response_time_ms"]
        p95 = np.percentile(resource_data, 95)
        p99 = np.percentile(resource_data, 99)
        p999 = np.percentile(resource_data, 99.9)
        max_time = resource_data.max()

        summary += f"{resource}:\n"
        summary += f"  P95: {p95:.1f}ms\n"
        summary += f"  P99: {p99:.1f}ms\n"
        summary += f"  P99.9: {p999:.1f}ms\n"
        summary += f"  Max: {max_time:.1f}ms\n"
        summary += f"  P99/P95 ratio: {p99/p95:.2f}x\n\n"

    return summary


if __name__ == "__main__":
    # Create P99-focused dashboard
    create_p99_focused_dashboard()
    print("P99 analysis dashboard created!")
