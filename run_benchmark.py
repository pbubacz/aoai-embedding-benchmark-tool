#!/usr/bin/env python3
"""
Quick start script for Azure OpenAI Embeddings Benchmark
"""

import subprocess
import sys
import os


def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]
        )
        print("✅ Requirements installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False
    return True


def check_env_file():
    """Check if .env file is properly configured"""
    if not os.path.exists(".env"):
        print("❌ .env file not found!")
        return False

    with open(".env", "r") as f:
        content = f.read()

    if "YOUR_RESOURCE_NAME" in content or "YOUR_API_KEY" in content:
        print(
            "❌ Please update the .env file with your actual Azure OpenAI resource details!"
        )
        print("   Edit the .env file and replace:")
        print("   - YOUR_RESOURCE_NAME_1/2 with your actual resource names")
        print("   - YOUR_API_KEY_1/2 with your actual API keys")
        return False

    print("✅ .env file looks configured!")
    return True


def run_benchmark():
    """Run the benchmark"""
    print("Starting benchmark...")
    try:
        subprocess.check_call([sys.executable, "embedding_benchmark.py"])
        print("✅ Benchmark completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Benchmark failed: {e}")
        return False


def run_p99_analysis():
    """Run P99 analysis"""
    print("Creating P99 analysis dashboard...")
    try:
        subprocess.check_call([sys.executable, "p99_analysis.py"])
        print("✅ P99 analysis completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ P99 analysis failed: {e}")
        return False


def main():
    """Main function"""
    print("🚀 Azure OpenAI Embeddings Benchmark Tool")
    print("=" * 50)

    # Step 1: Install requirements
    # if not install_requirements():
    #     return

    # Step 2: Check configuration
    if not check_env_file():
        return

    # Step 3: Run benchmark
    if not run_benchmark():
        return

    # Step 4: Run P99 analysis
    if not run_p99_analysis():
        return

    print("\n🎉 All done! Check these files:")
    print("   📊 benchmark_dashboard.html - Main interactive dashboard")
    print("   📈 p99_dashboard.html - P99 focused analysis")
    print("   📄 benchmark_results.csv - Raw data for further analysis")
    print("   📋 benchmark_results.json - Detailed results")


if __name__ == "__main__":
    main()
