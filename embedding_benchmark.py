import requests
import time
import json
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from plotly.subplots import make_subplots
from dotenv import load_dotenv
import os
from datetime import datetime
from typing import List, Dict
import logging
from tqdm import tqdm

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class AzureOpenAIBenchmark:
    def __init__(self):
        self.resource_1 = {
            "endpoint": os.getenv("RESOURCE_1_ENDPOINT"),
            "api_key": os.getenv("RESOURCE_1_API_KEY"),
            "name": os.getenv("RESOURCE_1_NAME", "Resource_1"),
            "deployment_name": os.getenv(
                "RESOURCE_1_DEPLOYMENT_NAME", "text-embedding-3-large"
            ),
        }
        self.resource_2 = {
            "endpoint": os.getenv("RESOURCE_2_ENDPOINT"),
            "api_key": os.getenv("RESOURCE_2_API_KEY"),
            "name": os.getenv("RESOURCE_2_NAME", "Resource_2"),
            "deployment_name": os.getenv(
                "RESOURCE_2_DEPLOYMENT_NAME", "text-embedding-3-large"
            ),
        }
        self.num_requests = int(os.getenv("NUM_REQUESTS", 100))
        self.sample_text = os.getenv("SAMPLE_TEXT", "Sample Document goes here")
        # Flag to choose endpoint type: True for /deployments, False for /v1
        self.use_deployments_endpoint = (
            os.getenv("USE_DEPLOYMENTS_ENDPOINT", "true").lower() == "true"
        )

        # Validate configuration
        self._validate_config()

    def _validate_config(self):
        """Validate that all required configuration is present"""
        for resource_name, resource in [
            ("Resource 1", self.resource_1),
            ("Resource 2", self.resource_2),
        ]:
            if not resource["endpoint"] or not resource["api_key"]:
                raise ValueError(
                    f"Missing configuration for {resource_name}. Please check your .env file."
                )
            if not resource["deployment_name"]:
                raise ValueError(
                    f"Missing deployment name for {resource_name}. Please check your .env file."
                )
            if (
                "YOUR_RESOURCE_NAME" in resource["endpoint"]
                or "YOUR_API_KEY" in resource["api_key"]
                or "YOUR_DEPLOYMENT_NAME" in resource["deployment_name"]
            ):
                raise ValueError(
                    f"Please update the placeholder values in .env file for {resource_name}"
                )

    def call_embedding_api_sync(self, resource: Dict, request_id: int) -> Dict:
        """Make a single synchronous API call to get embeddings and measure response time"""
        if self.use_deployments_endpoint:
            url = f"{resource['endpoint']}/openai/deployments/{resource['deployment_name']}/embeddings?api-version=2024-10-21"
            payload = {
                "input": self.sample_text,
            }
        else:
            url = f"{resource['endpoint']}/openai/v1/embeddings"
            payload = {
                "input": self.sample_text,
                "model": resource["deployment_name"],
            }

        headers = {"Content-Type": "application/json", "api-key": resource["api_key"]}

        start_time = time.time()
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            end_time = time.time()
            response_time = (end_time - start_time) * 1000  # Convert to milliseconds

            if response.status_code == 200:
                data = response.json()
                return {
                    "resource": resource["name"],
                    "request_id": request_id,
                    "response_time_ms": response_time,
                    "status": "success",
                    "timestamp": datetime.now().isoformat(),
                    "embedding_length": (
                        len(data["data"][0]["embedding"]) if data.get("data") else 0
                    ),
                }
            else:
                logger.error(
                    f"API call failed for {resource['name']}: {response.status_code} - {response.text}"
                )
                return {
                    "resource": resource["name"],
                    "request_id": request_id,
                    "response_time_ms": response_time,
                    "status": "error",
                    "timestamp": datetime.now().isoformat(),
                    "error": f"HTTP {response.status_code}: {response.text}",
                    "embedding_length": 0,
                }
        except Exception as e:
            end_time = time.time()
            response_time = (end_time - start_time) * 1000
            logger.error(f"Exception during API call for {resource['name']}: {str(e)}")
            return {
                "resource": resource["name"],
                "request_id": request_id,
                "response_time_ms": response_time,
                "status": "error",
                "timestamp": datetime.now().isoformat(),
                "error": str(e),
                "embedding_length": 0,
            }

    def run_benchmark_sequential(self) -> List[Dict]:
        """Run benchmark for both resources sequentially, one call at a time"""
        endpoint_type = "/deployments" if self.use_deployments_endpoint else "/v1"
        logger.info(
            f"Starting sequential benchmark with {self.num_requests} requests per resource using {endpoint_type} endpoint"
        )
        logger.info(
            f"Resource 1: {self.resource_1['name']} - Deployment: {self.resource_1['deployment_name']}"
        )
        logger.info(
            f"Resource 2: {self.resource_2['name']} - Deployment: {self.resource_2['deployment_name']}"
        )

        results = []

        logger.info("Executing API calls sequentially (one at a time)...")

        # Process Resource 1 first
        logger.info(
            f"Processing {self.num_requests} requests for {self.resource_1['name']}..."
        )
        with tqdm(
            total=self.num_requests,
            desc=f"Resource 1: {self.resource_1['name']}",
            unit="req",
        ) as pbar:
            for i in range(self.num_requests):
                request_id = i + 1
                result = self.call_embedding_api_sync(self.resource_1, request_id)
                results.append(result)

                # Update progress bar with status info
                status = result.get("status", "unknown")
                response_time = result.get("response_time_ms", 0)
                pbar.set_postfix(status=status, time_ms=f"{response_time:.1f}")
                pbar.update(1)

                # Small delay between calls to ensure clean separation
                time.sleep(0.1)

        # Process Resource 2 second
        logger.info(
            f"Processing {self.num_requests} requests for {self.resource_2['name']}..."
        )
        with tqdm(
            total=self.num_requests,
            desc=f"Resource 2: {self.resource_2['name']}",
            unit="req",
        ) as pbar:
            for i in range(self.num_requests):
                request_id = i + 1
                result = self.call_embedding_api_sync(self.resource_2, request_id)
                results.append(result)

                # Update progress bar with status info
                status = result.get("status", "unknown")
                response_time = result.get("response_time_ms", 0)
                pbar.set_postfix(status=status, time_ms=f"{response_time:.1f}")
                pbar.update(1)

                # Small delay between calls to ensure clean separation
                time.sleep(0.1)

        logger.info(f"Completed {len(results)} API calls sequentially")
        return results

    def save_results(
        self, results: List[Dict], filename: str = "benchmark_results.json"
    ):
        """Save results to JSON file"""
        with open(filename, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {filename}")

    def analyze_results(self, results: List[Dict]) -> pd.DataFrame:
        """Analyze benchmark results and calculate statistics"""
        df = pd.DataFrame(results)

        # Filter only successful requests for analysis
        success_df = df[df["status"] == "success"].copy()

        if success_df.empty:
            logger.warning("No successful requests found!")
            return df

        # Calculate statistics by resource
        stats = (
            success_df.groupby("resource")["response_time_ms"]
            .agg(
                [
                    "count",
                    "mean",
                    "median",
                    "std",
                    "min",
                    "max",
                    lambda x: np.percentile(x, 95),  # P95
                    lambda x: np.percentile(x, 99),  # P99
                ]
            )
            .round(2)
        )

        stats.columns = [
            "Count",
            "Mean",
            "Median",
            "StdDev",
            "Min",
            "Max",
            "P95",
            "P99",
        ]

        logger.info("Benchmark Statistics:")
        logger.info(f"\n{stats}")

        return df

    def create_interactive_dashboard(
        self, df: pd.DataFrame, output_file: str = "benchmark_dashboard.html"
    ):
        """Create interactive HTML dashboard with multiple visualizations"""

        # Filter successful requests
        success_df = df[df["status"] == "success"].copy()

        if success_df.empty:
            logger.error("No successful requests to visualize!")
            return

        # Create subplots
        fig = make_subplots(
            rows=3,
            cols=2,
            subplot_titles=[
                "Response Time Distribution",
                "Box Plot Comparison",
                "Response Time Over Requests (Rolling Average)",
                "Percentile Comparison",
                "Success Rate by Resource",
                "Response Time Histogram",
            ],
            specs=[
                [{"type": "scatter"}, {"type": "box"}],
                [{"type": "scatter"}, {"type": "bar"}],
                [{"type": "bar"}, {"type": "histogram"}],
            ],
        )

        resources = success_df["resource"].unique()
        colors = ["#1f77b4", "#ff7f0e"]  # Blue and Orange

        # 1. Response Time Distribution (Scatter Plot)
        for i, resource in enumerate(resources):
            resource_data = success_df[success_df["resource"] == resource]
            fig.add_trace(
                go.Scatter(
                    x=resource_data["request_id"],
                    y=resource_data["response_time_ms"],
                    mode="markers",
                    name=f"{resource} - Response Times",
                    marker=dict(color=colors[i], size=6),
                    showlegend=True,
                ),
                row=1,
                col=1,
            )

        # 2. Box Plot Comparison
        for i, resource in enumerate(resources):
            resource_data = success_df[success_df["resource"] == resource]
            fig.add_trace(
                go.Box(
                    y=resource_data["response_time_ms"],
                    name=resource,
                    marker_color=colors[i],
                    showlegend=False,
                ),
                row=1,
                col=2,
            )

        # 3. Response Time Over Requests (Line Plot)
        for i, resource in enumerate(resources):
            resource_data = success_df[success_df["resource"] == resource].sort_values(
                "request_id"
            )
            # Calculate rolling average
            resource_data["rolling_avg"] = (
                resource_data["response_time_ms"]
                .rolling(window=10, min_periods=1)
                .mean()
            )
            fig.add_trace(
                go.Scatter(
                    x=resource_data["request_id"],
                    y=resource_data["rolling_avg"],
                    mode="lines",
                    name=f"{resource} - Rolling Avg (10)",
                    line=dict(color=colors[i], width=2),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

        # 4. Percentile Comparison
        percentiles = [50, 75, 90, 95, 99]
        percentile_data = []

        for resource in resources:
            resource_data = success_df[success_df["resource"] == resource][
                "response_time_ms"
            ]
            for p in percentiles:
                percentile_data.append(
                    {
                        "Resource": resource,
                        "Percentile": f"P{p}",
                        "Value": np.percentile(resource_data, p),
                    }
                )

        percentile_df = pd.DataFrame(percentile_data)

        for i, resource in enumerate(resources):
            resource_perc = percentile_df[percentile_df["Resource"] == resource]
            fig.add_trace(
                go.Bar(
                    x=resource_perc["Percentile"],
                    y=resource_perc["Value"],
                    name=f"{resource} - Percentiles",
                    marker_color=colors[i],
                    showlegend=False,
                ),
                row=2,
                col=2,
            )

        # 5. Success Rate by Resource
        success_rate = (
            df.groupby("resource")["status"]
            .apply(lambda x: (x == "success").mean() * 100)
            .reset_index()
        )
        success_rate.columns = ["Resource", "Success_Rate"]

        fig.add_trace(
            go.Bar(
                x=success_rate["Resource"],
                y=success_rate["Success_Rate"],
                name="Success Rate",
                marker_color=["#2ecc71", "#e74c3c"],
                text=[f"{rate:.1f}%" for rate in success_rate["Success_Rate"]],
                textposition="auto",
                showlegend=False,
            ),
            row=3,
            col=1,
        )

        # 6. Response Time Histogram
        for i, resource in enumerate(resources):
            resource_data = success_df[success_df["resource"] == resource]
            fig.add_trace(
                go.Histogram(
                    x=resource_data["response_time_ms"],
                    name=f"{resource} - Distribution",
                    opacity=0.7,
                    marker_color=colors[i],
                    showlegend=False,
                    nbinsx=30,
                ),
                row=3,
                col=2,
            )

        # Update layout
        fig.update_layout(
            height=1200,
            title_text=f"Azure OpenAI Embeddings Benchmark Dashboard - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            title_x=0.5,
            showlegend=True,
            template="plotly_white",
        )

        # Update axes labels
        fig.update_xaxes(title_text="Request ID", row=1, col=1)
        fig.update_yaxes(title_text="Response Time (ms)", row=1, col=1)

        fig.update_yaxes(title_text="Response Time (ms)", row=1, col=2)

        fig.update_xaxes(title_text="Request ID", row=2, col=1)
        fig.update_yaxes(title_text="Response Time (ms)", row=2, col=1)

        fig.update_xaxes(title_text="Percentile", row=2, col=2)
        fig.update_yaxes(title_text="Response Time (ms)", row=2, col=2)

        fig.update_xaxes(title_text="Resource", row=3, col=1)
        fig.update_yaxes(title_text="Success Rate (%)", row=3, col=1)

        fig.update_xaxes(title_text="Response Time (ms)", row=3, col=2)
        fig.update_yaxes(title_text="Frequency", row=3, col=2)

        # Add summary statistics as annotations
        stats_text = self._generate_stats_summary(success_df)
        fig.add_annotation(
            text=stats_text,
            xref="paper",
            yref="paper",
            x=0.02,
            y=0.98,
            showarrow=False,
            font=dict(size=10, family="monospace"),
            bgcolor="white",
            bordercolor="black",
            borderwidth=1,
        )

        # Save the dashboard
        fig.write_html(output_file)
        logger.info(f"Interactive dashboard saved to {output_file}")

    def _generate_stats_summary(self, df: pd.DataFrame) -> str:
        """Generate summary statistics text"""
        stats = (
            df.groupby("resource")["response_time_ms"]
            .agg(
                [
                    "count",
                    "mean",
                    "median",
                    lambda x: np.percentile(x, 95),
                    lambda x: np.percentile(x, 99),
                ]
            )
            .round(2)
        )

        stats.columns = ["Count", "Mean", "Median", "P95", "P99"]

        summary = ""

        for resource in stats.index:
            summary += f"{resource}:\n"
            summary += f"  Count: {stats.loc[resource, 'Count']}\n"
            summary += f"  Mean: {stats.loc[resource, 'Mean']:.1f}ms\n"
            summary += f"  Median: {stats.loc[resource, 'Median']:.1f}ms\n"
            summary += f"  P95: {stats.loc[resource, 'P95']:.1f}ms\n"
            summary += f"  P99: {stats.loc[resource, 'P99']:.1f}ms\n\n"

        return summary


def main_sequential():
    """Main function to run the sequential benchmark"""
    benchmark = AzureOpenAIBenchmark()

    # Run the benchmark
    results = benchmark.run_benchmark_sequential()

    # Save raw results
    benchmark.save_results(results, "benchmark_results.json")

    # Analyze results
    df = benchmark.analyze_results(results)

    # Save results as CSV
    df.to_csv("benchmark_results.csv", index=False)
    logger.info("Results saved to benchmark_results.csv")

    # Create interactive dashboard
    benchmark.create_interactive_dashboard(df, "benchmark_dashboard.html")

    logger.info("Sequential benchmark completed successfully!")
    logger.info("Files created:")
    logger.info("  - benchmark_results.json (raw results)")
    logger.info("  - benchmark_results.csv (processed results)")
    logger.info("  - benchmark_dashboard.html (interactive dashboard)")


def main():
    """Main function to run the benchmark"""
    try:
        logger.info("Running benchmark in SEQUENTIAL mode")
        main_sequential()

    except Exception as e:
        logger.error(f"Benchmark failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
