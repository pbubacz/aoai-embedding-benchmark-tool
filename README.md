# Azure OpenAI Embeddings Benchmark Tool

This tool benchmarks two different Azure OpenAI embedding resources by making configurable numbers of API calls to each and measuring response times. It generates comprehensive performance analytics including P99 graphs and interactive visualizations.

## Features

- **Sequential Benchmarking**: Makes one API call at a time to eliminate interference
- **Real-time Progress Tracking**: Console progress bar showing completion percentage, request rate, and current resource status
- **Comprehensive Metrics**: Tracks response times, success rates, and error handling
- **Interactive Dashboard**: Generates HTML dashboard with multiple visualizations including:
  - Response time distribution scatter plots
  - Box plots for comparison
  - Rolling averages over time (10-request rolling window)
  - Percentile comparisons (P50, P75, P90, P95, P99)
  - Success rate analysis
  - Response time histograms
- **P99-Focused Analysis**: Additional specialized dashboard for tail latency analysis

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment**:
   Update the `.env` file with your Azure OpenAI resource details:
   ```env
   # Resource 1
   RESOURCE_1_ENDPOINT=https://your-resource-1.openai.azure.com
   RESOURCE_1_API_KEY=your-api-key-1
   RESOURCE_1_DEPLOYMENT_NAME=text-embedding-3-large
   RESOURCE_1_NAME=Resource_1

   # Resource 2
   RESOURCE_2_ENDPOINT=https://your-resource-2.openai.azure.com
   RESOURCE_2_API_KEY=your-api-key-2
   RESOURCE_2_DEPLOYMENT_NAME=text-embedding-3-large
   RESOURCE_2_NAME=Resource_2

   # Test Configuration
   NUM_REQUESTS=100
   SAMPLE_TEXT=Sample Document goes here for embedding generation test

   # Endpoint Configuration
   # Set to "true" to use /deployments endpoint, "false" to use /v1 endpoint
   USE_DEPLOYMENTS_ENDPOINT=true
   ```

## Usage

### Quick Start
Run the complete setup and benchmark:
```bash
python run_benchmark.py
```

### Manual Execution
Run just the benchmark:
```bash
python embedding_benchmark.py
```

### P99 Analysis
Generate specialized P99 tail latency dashboard:
```bash
python p99_analysis.py
```

## Output Files

The tool generates the following output files:

### Main Benchmark
1. **`benchmark_results.json`**: Raw results in JSON format
2. **`benchmark_results.csv`**: Processed results for further analysis
3. **`benchmark_dashboard.html`**: Interactive HTML dashboard with comprehensive visualizations

### P99 Analysis
4. **`p99_dashboard.html`**: Specialized dashboard focusing on tail latency analysis (P95-P99.9)

## Dashboard Features

### Main Dashboard (`benchmark_dashboard.html`)
The interactive dashboard includes:

- **Response Time Distribution**: Scatter plot showing individual request response times
- **Box Plot Comparison**: Statistical comparison between resources
- **Trending Analysis**: Rolling average response times over requests (10-request window)
- **Percentile Analysis**: P50, P75, P90, P95, and P99 comparison
- **Success Rate**: Percentage of successful requests per resource
- **Distribution Histogram**: Response time frequency distribution

### P99 Dashboard (`p99_dashboard.html`)
The specialized P99 analysis dashboard includes:

- **P99 Comparison**: Direct P99 response time comparison between resources
- **Percentile Ladder**: Complete percentile view (P50-P99.9)
- **P99 vs Other Percentiles**: Side-by-side comparison of key percentiles
- **Tail Latency Analysis**: Detailed view of P95-P99.9 performance
- **P99 Summary**: Statistical summary with P99/P95 ratios


## Endpoint Configuration

The tool supports two types of Azure OpenAI endpoints:

### /deployments Endpoint (Recommended)
- **Format**: `{endpoint}/openai/deployments/{deployment_name}/embeddings?api-version=2024-10-21`
- **Configuration**: Set `USE_DEPLOYMENTS_ENDPOINT=true` in `.env`
- **Best for**: Standard Azure OpenAI deployments

### /v1 Endpoint
- **Format**: `{endpoint}/openai/v1/embeddings`
- **Configuration**: Set `USE_DEPLOYMENTS_ENDPOINT=false` in `.env`
- **Best for**: OpenAI-compatible endpoints

## Deployment Name Configuration

Each resource can use a different embedding model deployment:
- **RESOURCE_1_DEPLOYMENT_NAME**: Deployment name for first resource
- **RESOURCE_2_DEPLOYMENT_NAME**: Deployment name for second resource
- Common values: `text-embedding-3-large`, `text-embedding-3-small`, `text-embedding-ada-002`

## Key Metrics

The tool calculates and displays:
- **P99 (99th Percentile)**: 99% of requests completed faster than this time
- **P95 (95th Percentile)**: 95% of requests completed faster than this time
- **Mean/Median Response Times**
- **Success Rates**
- **Error Analysis**

## Error Handling

The tool handles:
- Network timeouts and connection errors
- API rate limiting
- Authentication failures
- Invalid responses
- Resource unavailability

## Execution Model

The tool uses **sequential execution** with the following characteristics:
- **One Call at a Time**: Makes exactly one API call at a time to eliminate timing interference
- **Resource Separation**: Processes all requests for Resource 1 first, then Resource 2
- **Clean Timing**: 0.1-second pause between calls ensures clean response time measurements
- **Timeout Handling**: 30-second timeout per request with proper error handling
- **Predictable Order**: Consistent execution order eliminates variability from concurrency

## Why Sequential Execution?

The tool has been designed for **sequential execution** to ensure accurate and consistent benchmarking:

- **Eliminates Timing Interference**: No concurrent threads affecting response time measurements
- **Consistent Results**: Predictable execution order produces repeatable benchmark results
- **Clean Measurements**: Each API call is measured in isolation without system resource contention
- **Easier Debugging**: Issues can be traced to specific calls in a predictable sequence
- **Real-world Simulation**: Many applications make sequential API calls, making this more representative

## Customization

You can customize:
- Number of requests (`NUM_REQUESTS` in .env)
- Sample text for embedding (`SAMPLE_TEXT` in .env)
- Delay between calls (modify `time.sleep()` in `run_benchmark_sequential()`)
- Request timeout (modify timeout in `requests.post()`)
- Visualization styles (modify Plotly configurations)

## Example Results

After running the benchmark, you'll see statistics like:

```text
Resource_1:
  Count: 100
  Mean: 245.3ms
  Median: 232.1ms
  P95: 387.5ms
  P99: 456.2ms

Resource_2:
  Count: 100
  Mean: 198.7ms
  Median: 189.4ms
  P95: 298.1ms
  P99: 345.8ms
```

## Troubleshooting

1. **Authentication Errors**: Verify your API keys and endpoints in `.env`
2. **Rate Limiting**: The tool uses sequential execution with small delays between calls to avoid rate limits
3. **Network Issues**: Check your internet connection and Azure resource availability
4. **Import Errors**: Ensure all dependencies are installed with `pip install -r requirements.txt`
5. **File Overwrite Issues**: Both dashboards will automatically overwrite existing files when regenerated

## Requirements

- Python 3.7+
- Azure OpenAI resources with embeddings capability
- Internet connection
- Valid Azure OpenAI API keys

## Dependencies

The tool requires the following Python packages (automatically installed via `requirements.txt`):
- `requests` - HTTP library for API calls
- `pandas` - Data analysis and manipulation
- `numpy` - Numerical computing
- `plotly` - Interactive visualizations
- `python-dotenv` - Environment variable management
- `tqdm` - Progress bar display
