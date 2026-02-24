#!/usr/bin/env python3
"""
Component 5: Testing and Evaluation - Comprehensive Test Runner
Runs all tests with coverage reporting and performance analysis
"""

import subprocess
import sys
import os
import time
from pathlib import Path
import json
from datetime import datetime


def run_command(cmd, description, capture_output=False):
    """Run a command and return result"""
    print(f"\n🔧 {description}")
    print("-" * 50)

    start_time = time.time()

    try:
        if capture_output:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
        else:
            result = subprocess.run(cmd, shell=True, timeout=300)

        end_time = time.time()
        duration = end_time - start_time

        if result.returncode == 0:
            print(f"✅ {description} completed in {duration:.2f}s")
            return True, result.stdout if capture_output else ""
        else:
            print(f"❌ {description} failed with code {result.returncode}")
            if capture_output and result.stderr:
                print(f"Error: {result.stderr}")
            return False, result.stderr if capture_output else ""

    except subprocess.TimeoutExpired:
        print(f"⏰ {description} timed out after 300s")
        return False, "Timeout"
    except Exception as e:
        print(f"❌ {description} failed with error: {e}")
        return False, str(e)


def install_test_dependencies():
    """Install additional test dependencies if needed"""
    try:
        import pytest
        import coverage
        import psutil
        print("✅ Test dependencies already available")
        return True
    except ImportError:
        print("Installing test dependencies...")
        success, _ = run_command(
            f"{sys.executable} -m pip install pytest pytest-cov coverage psutil memory-profiler",
            "Installing test dependencies"
        )
        return success


def run_unit_tests():
    """Run unit tests"""
    cmd = "python -m pytest tests/unit/ -v --tb=short --durations=10"
    return run_command(cmd, "Running Unit Tests")


def run_integration_tests():
    """Run integration tests"""
    cmd = "python -m pytest tests/integration/ -v --tb=short --durations=10"
    return run_command(cmd, "Running Integration Tests")


def run_performance_tests():
    """Run performance tests"""
    cmd = "python -m pytest tests/performance/ -v --tb=short --durations=10 -m \"not slow\""
    return run_command(cmd, "Running Performance Tests")


def run_acceptance_tests():
    """Run acceptance criteria tests"""
    cmd = 'python -m pytest tests/ -k "acceptance" -v --tb=short'
    return run_command(cmd, "Running Acceptance Tests")


def run_coverage_analysis():
    """Run tests with coverage analysis"""
    # Create coverage directory
    coverage_dir = Path("test_reports")
    coverage_dir.mkdir(exist_ok=True)

    # Run tests with coverage
    cmd = f"python -m pytest tests/ --cov=src --cov-report=html:{coverage_dir}/htmlcov --cov-report=xml:{coverage_dir}/coverage.xml --cov-report=term-missing --cov-fail-under=85"
    success, output = run_command(cmd, "Running Tests with Coverage Analysis", capture_output=True)

    if success:
        # Extract coverage percentage from output
        lines = output.split('\n')
        for line in lines:
            if 'TOTAL' in line and '%' in line:
                print(f"📊 {line.strip()}")

    return success, output


def run_rag_evaluation():
    """Run RAG evaluation tests"""
    cmd = "python -m pytest tests/integration/test_rag_evaluation.py -v --tb=short"
    return run_command(cmd, "Running RAG Evaluation Tests")


def generate_performance_report():
    """Generate performance benchmarking report"""
    print("\n📈 Generating Performance Report")
    print("-" * 50)

    try:
        # Run performance tests and capture results
        cmd = "python -m pytest tests/performance/ -v --tb=short --durations=0 --benchmark-only"
        success, output = run_command(cmd, "Running Performance Benchmarks", capture_output=True)

        if success:
            # Parse and summarize performance results
            performance_summary = {
                "timestamp": datetime.now().isoformat(),
                "system_info": {
                    "platform": sys.platform,
                    "python_version": sys.version,
                    "cpu_count": os.cpu_count()
                },
                "benchmarks": {}
            }

            # Extract benchmark results from output
            lines = output.split('\n')
            current_test = None

            for line in lines:
                if line.startswith('tests/performance/'):
                    current_test = line.split()[0]
                    performance_summary["benchmarks"][current_test] = {}

                elif current_test and ('elapsed_time' in line or 'memory' in line.lower()):
                    # Extract performance metrics
                    if 'elapsed_time' in line:
                        try:
                            time_val = float(line.split()[-2])  # Extract time value
                            performance_summary["benchmarks"][current_test]["elapsed_time"] = time_val
                        except (ValueError, IndexError):
                            pass

            # Save performance report
            report_file = Path("test_reports/performance_report.json")
            with open(report_file, 'w') as f:
                json.dump(performance_summary, f, indent=2)

            print(f"✅ Performance report saved to {report_file}")
            return True
        else:
            print("❌ Performance benchmarking failed")
            return False

    except Exception as e:
        print(f"❌ Performance report generation failed: {e}")
        return False


def run_all_tests():
    """Run complete test suite"""
    print("🚀 COMPONENT 5: TESTING AND EVALUATION")
    print("=" * 60)
    print("Running comprehensive test suite...")

    # Create reports directory
    Path("test_reports").mkdir(exist_ok=True)

    # Test results summary
    results = {
        "timestamp": datetime.now().isoformat(),
        "tests": {}
    }

    # Install dependencies
    if not install_test_dependencies():
        print("❌ Failed to install test dependencies")
        return False

    # Run test suites
    test_suites = [
        ("unit_tests", run_unit_tests),
        ("integration_tests", run_integration_tests),
        ("acceptance_tests", run_acceptance_tests),
        ("rag_evaluation", run_rag_evaluation),
        ("performance_tests", run_performance_tests),
        ("coverage_analysis", run_coverage_analysis)
    ]

    all_passed = True

    for suite_name, test_func in test_suites:
        success, _ = test_func()
        results["tests"][suite_name] = success
        if not success:
            all_passed = False

    # Generate performance report
    perf_success = generate_performance_report()
    results["tests"]["performance_report"] = perf_success

    # Save summary report
    summary_file = Path("test_reports/test_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(results, f, indent=2)

    # Print final summary
    print("\n" + "=" * 60)
    print("🎯 COMPONENT 5 TEST SUMMARY")
    print("=" * 60)

    print("Test Suites:")
    for suite_name, passed in results["tests"].items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {suite_name.replace('_', ' ').title()}: {status}")

    total_tests = len(results["tests"])
    passed_tests = sum(1 for p in results["tests"].values() if p)
    success_rate = (passed_tests / total_tests) * 100

    print(f"\nOverall: {passed_tests}/{total_tests} test suites passed ({success_rate:.1f}%)")

    if all_passed:
        print("\n🎉 ALL TESTS PASSED!")
        print("✅ Component 5 acceptance criteria met")
        print("\n📊 Generated reports:")
        print("  - Coverage report: test_reports/htmlcov/index.html")
        print("  - Coverage XML: test_reports/coverage.xml")
        print("  - Performance report: test_reports/performance_report.json")
        print("  - Test summary: test_reports/test_summary.json")

        return True
    else:
        print("\n❌ Some tests failed")
        print("Check the output above for details")
        return False


def main():
    """Main entry point"""
    if len(sys.argv) > 1:
        # Allow running specific test suites
        test_type = sys.argv[1]

        if test_type == "unit":
            success, _ = run_unit_tests()
        elif test_type == "integration":
            success, _ = run_integration_tests()
        elif test_type == "performance":
            success, _ = run_performance_tests()
        elif test_type == "coverage":
            success, _ = run_coverage_analysis()
        elif test_type == "rag":
            success, _ = run_rag_evaluation()
        else:
            print(f"Unknown test type: {test_type}")
            print("Available: unit, integration, performance, coverage, rag")
            return 1
    else:
        # Run all tests
        success = run_all_tests()

    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
