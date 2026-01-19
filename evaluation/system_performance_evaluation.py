"""
System Performance Evaluation Script

Đánh giá hiệu năng hệ thống Local-first và Efficient AI:
- Latency measurements: CLIP encoding, Gemma extraction, Neo4j Safety Gate query
- Resource consumption: RAM/GPU usage on local machine
- Chứng minh tính khả thi của việc triển khai local mà không cần Cloud

Single-Sample Mode: Test 1 sample đại diện cho mỗi component với nhiều runs để có statistics đáng tin cậy.
"""

import json
import csv
import sys
import os
import time
import statistics
from pathlib import Path
from typing import Any
from datetime import datetime

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent  # Go up one level from evaluation/ to project root
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import psutil
from PIL import Image

# Fix encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Force unbuffered output
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

from src.services.clip_embedder import get_clip_embedder
from src.services.gemma_extractor_ollama import get_gemma_extractor_ollama
from src.services.neo4j_service import Neo4jService
from src.data.dietary_restrictions import DIETARY_RESTRICTIONS


class ResourceMonitor:
    """Monitor system resource usage (RAM/GPU)."""
    
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.cuda_available = torch.cuda.is_available()
        self.mps_available = torch.backends.mps.is_available()
    
    def get_memory_usage_mb(self) -> float:
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / (1024 * 1024)
    
    def get_gpu_memory_mb(self) -> dict[str, float] | None:
        """Get GPU memory usage in MB if available."""
        if not self.cuda_available:
            return None
        
        gpu_stats = {}
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / (1024 * 1024)
            reserved = torch.cuda.memory_reserved(i) / (1024 * 1024)
            gpu_stats[f"cuda:{i}"] = {
                "allocated_mb": allocated,
                "reserved_mb": reserved,
            }
        return gpu_stats
    
    def get_system_memory_info(self) -> dict[str, Any]:
        """Get system-wide memory information."""
        mem = psutil.virtual_memory()
        return {
            "total_gb": mem.total / (1024 ** 3),
            "available_gb": mem.available / (1024 ** 3),
            "used_gb": mem.used / (1024 ** 3),
            "percent": mem.percent,
        }


def benchmark_clip_encoding(
    clip_embedder,
    image_path: Path,
    num_runs: int = 10,
    warmup_runs: int = 3,
) -> dict[str, Any]:
    """Benchmark CLIP image encoding latency.
    
    Tests 1 image đại diện với nhiều runs để có statistics đáng tin cậy.
    Avg processing time của 1 ảnh = mean latency từ tất cả runs.
    
    Args:
        clip_embedder: CLIP embedder instance
        image_path: Path to the test image (single image)
        num_runs: Number of test runs (default: 10 for good statistics)
        warmup_runs: Number of warmup runs (excluded from stats)
        
    Returns:
        Dictionary with latency statistics and resource usage
    """
    print("\n" + "="*80, flush=True)
    print("📸 Benchmarking CLIP Image Encoding", flush=True)
    print("="*80, flush=True)
    
    monitor = ResourceMonitor()
    
    # Measure baseline memory (after model load)
    baseline_memory = monitor.get_memory_usage_mb()
    baseline_gpu = monitor.get_gpu_memory_mb()
    
    print(f"\n🔧 Device: {clip_embedder._device}", flush=True)
    print(f"📊 Baseline Memory: {baseline_memory:.2f} MB", flush=True)
    if baseline_gpu:
        for device, stats in baseline_gpu.items():
            print(f"   GPU {device}: {stats['allocated_mb']:.2f} MB allocated", flush=True)
    
    if not image_path.exists():
        return {
            "error": f"Image not found: {image_path}",
            "device": clip_embedder._device,
        }
    
    print(f"\n📷 Test Image: {image_path.name}", flush=True)
    print(f"⏱️  Running {num_runs} runs (after {warmup_runs} warmup runs) to calculate avg processing time...", flush=True)
    
    # Warmup runs
    if warmup_runs > 0:
        print(f"\n🔥 Warming up with {warmup_runs} runs...", flush=True)
        for i in range(warmup_runs):
            try:
                _ = clip_embedder.embed_image(image_path)
                print(f"   Warmup {i+1}/{warmup_runs} completed", flush=True)
            except Exception as e:
                print(f"   ⚠️ Warmup {i+1} failed: {e}", flush=True)
    
    # Benchmark runs
    latencies = []
    print(f"\n⏱️  Running {num_runs} benchmark runs...", flush=True)
    
    for run in range(num_runs):
        # Time the encoding
        start_time = time.perf_counter()
        try:
            embedding = clip_embedder.embed_image(image_path)
            end_time = time.perf_counter()
            
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
            
            print(f"   Run {run+1}/{num_runs}: {latency_ms:.2f} ms", flush=True)
            
        except Exception as e:
            print(f"   ✗ Run {run+1} failed: {e}", flush=True)
            continue
    
    # Calculate overall statistics
    if not latencies:
        return {
            "error": "No successful runs",
            "device": clip_embedder._device,
        }
    
    results = {
        "component": "CLIP Image Encoding",
        "device": clip_embedder._device,
        "test_image": image_path.name,
        "total_runs": len(latencies),
        "latency_stats": {
            "mean_ms": statistics.mean(latencies),  # Avg processing time của 1 ảnh
            "median_ms": statistics.median(latencies),
            "min_ms": min(latencies),
            "max_ms": max(latencies),
            "std_ms": statistics.stdev(latencies) if len(latencies) > 1 else 0,
            "p95_ms": np.percentile(latencies, 95) if len(latencies) > 1 else latencies[0],
            "p99_ms": np.percentile(latencies, 99) if len(latencies) > 1 else latencies[0],
        },
        "memory_usage": {
            "baseline_mb": baseline_memory,
            "peak_mb": monitor.get_memory_usage_mb(),
        },
        "gpu_memory": baseline_gpu,
    }
    
    # Print summary
    print(f"\n{'='*80}", flush=True)
    print("📊 CLIP Encoding Results:", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  Avg Processing Time (Mean): {results['latency_stats']['mean_ms']:.2f} ms ({results['latency_stats']['mean_ms']/1000:.3f} s)", flush=True)
    print(f"  Median: {results['latency_stats']['median_ms']:.2f} ms", flush=True)
    print(f"  Min: {results['latency_stats']['min_ms']:.2f} ms | Max: {results['latency_stats']['max_ms']:.2f} ms", flush=True)
    print(f"  Std Dev: {results['latency_stats']['std_ms']:.2f} ms", flush=True)
    print(f"  P95: {results['latency_stats']['p95_ms']:.2f} ms | P99: {results['latency_stats']['p99_ms']:.2f} ms", flush=True)
    print(f"  Memory: {baseline_memory:.2f} MB → {results['memory_usage']['peak_mb']:.2f} MB", flush=True)
    if baseline_gpu:
        for device, stats in baseline_gpu.items():
            print(f"  GPU {device}: {stats['allocated_mb']:.2f} MB", flush=True)
    
    return results


def benchmark_gemma_extraction(
    gemma_extractor,
    description: str,
    num_runs: int = 10,
    warmup_runs: int = 2,
) -> dict[str, Any]:
    """Benchmark Gemma 3 1B ingredient extraction latency.
    
    Tests 1 description đại diện với nhiều runs để có statistics đáng tin cậy.
    Avg processing time của 1 description = mean latency từ tất cả runs.
    
    Args:
        gemma_extractor: Gemma extractor instance
        description: Single dish description to test
        num_runs: Number of test runs (default: 10 for good statistics)
        warmup_runs: Number of warmup runs (excluded from stats)
        
    Returns:
        Dictionary with latency statistics and resource usage
    """
    print("\n" + "="*80, flush=True)
    print("🧠 Benchmarking Gemma 3 1B Ingredient Extraction", flush=True)
    print("="*80, flush=True)
    
    monitor = ResourceMonitor()
    
    # Measure baseline memory (after model load)
    baseline_memory = monitor.get_memory_usage_mb()
    baseline_gpu = monitor.get_gpu_memory_mb()
    
    # Support both legacy extractor with _device and new Ollama-based one with device property
    device = getattr(gemma_extractor, "_device", getattr(gemma_extractor, "device", "auto"))
    print(f"\n🔧 Device: {device}", flush=True)
    print(f"📊 Baseline Memory: {baseline_memory:.2f} MB", flush=True)
    if baseline_gpu:
        for device, stats in baseline_gpu.items():
            print(f"   GPU {device}: {stats['allocated_mb']:.2f} MB allocated", flush=True)
    
    desc_preview = description[:80] + "..." if len(description) > 80 else description
    print(f"\n📝 Test Description: {desc_preview}", flush=True)
    print(f"⏱️  Running {num_runs} runs (after {warmup_runs} warmup runs) to calculate avg processing time...", flush=True)
    
    # Warmup runs
    if warmup_runs > 0:
        print(f"\n🔥 Warming up with {warmup_runs} runs...", flush=True)
        for i in range(warmup_runs):
            try:
                _ = gemma_extractor.extract_from_description(description)
                print(f"   Warmup {i+1}/{warmup_runs} completed", flush=True)
            except Exception as e:
                print(f"   ⚠️ Warmup {i+1} failed: {e}", flush=True)
    
    # Benchmark runs
    latencies = []
    print(f"\n⏱️  Running {num_runs} benchmark runs...", flush=True)
    
    for run in range(num_runs):
        # Time the extraction
        start_time = time.perf_counter()
        try:
            result = gemma_extractor.extract_from_description(description)
            end_time = time.perf_counter()
            
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
            
            num_ingredients = len(result.get('ingredients', []))
            
            print(f"   Run {run+1}/{num_runs}: {latency_ms:.2f} ms ({num_ingredients} ingredients)", flush=True)
            
        except Exception as e:
            print(f"   ✗ Run {run+1} failed: {e}", flush=True)
            continue
    
    # Calculate overall statistics
    if not latencies:
        return {
            "error": "No successful runs",
            "device": device,
        }
    
    results = {
        "component": "Gemma 3 1B Ingredient Extraction",
        "device": device,
        "description_preview": desc_preview,
        "total_runs": len(latencies),
        "latency_stats": {
            "mean_ms": statistics.mean(latencies),  # Avg processing time của 1 description
            "median_ms": statistics.median(latencies),
            "min_ms": min(latencies),
            "max_ms": max(latencies),
            "std_ms": statistics.stdev(latencies) if len(latencies) > 1 else 0,
            "p95_ms": np.percentile(latencies, 95) if len(latencies) > 1 else latencies[0],
            "p99_ms": np.percentile(latencies, 99) if len(latencies) > 1 else latencies[0],
        },
        "memory_usage": {
            "baseline_mb": baseline_memory,
            "peak_mb": monitor.get_memory_usage_mb(),
        },
        "gpu_memory": baseline_gpu,
    }
    
    # Print summary
    print(f"\n{'='*80}", flush=True)
    print("📊 Gemma Extraction Results:", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  Avg Processing Time (Mean): {results['latency_stats']['mean_ms']:.2f} ms ({results['latency_stats']['mean_ms']/1000:.3f} s)", flush=True)
    print(f"  Median: {results['latency_stats']['median_ms']:.2f} ms ({results['latency_stats']['median_ms']/1000:.3f} s)", flush=True)
    print(f"  Min: {results['latency_stats']['min_ms']:.2f} ms | Max: {results['latency_stats']['max_ms']:.2f} ms", flush=True)
    print(f"  Std Dev: {results['latency_stats']['std_ms']:.2f} ms", flush=True)
    print(f"  P95: {results['latency_stats']['p95_ms']:.2f} ms | P99: {results['latency_stats']['p99_ms']:.2f} ms", flush=True)
    print(f"  Memory: {baseline_memory:.2f} MB → {results['memory_usage']['peak_mb']:.2f} MB", flush=True)
    if baseline_gpu:
        for device, stats in baseline_gpu.items():
            print(f"  GPU {device}: {stats['allocated_mb']:.2f} MB", flush=True)
    
    return results


def benchmark_neo4j_safety_gate(
    neo4j_service: Neo4jService,
    restriction_names: list[str],
    num_runs: int = 10,
    limit: int = 10,
) -> dict[str, Any]:
    """Benchmark Neo4j Safety Gate query (multi-step lookup) latency.
    
    Tests 1 restriction combination đại diện với nhiều runs để có statistics đáng tin cậy.
    Avg processing time của 1 query = mean latency từ tất cả runs.
    
    Args:
        neo4j_service: Neo4j service instance
        restriction_names: Single restriction combination to test (e.g., ["vegetarian"])
        num_runs: Number of test runs (default: 10 for good statistics)
        limit: Number of dishes to return in query
        
    Returns:
        Dictionary with latency statistics
    """
    print("\n" + "="*80, flush=True)
    print("🗄️  Benchmarking Neo4j Safety Gate Query (Multi-step Lookup)", flush=True)
    print("="*80, flush=True)
    
    monitor = ResourceMonitor()
    baseline_memory = monitor.get_memory_usage_mb()
    
    print(f"\n📊 Baseline Memory: {baseline_memory:.2f} MB", flush=True)
    
    combo_str = ", ".join(restriction_names) if restriction_names else "None"
    print(f"\n🔒 Test Restriction Combination: [{combo_str}]", flush=True)
    print(f"⏱️  Running {num_runs} runs to calculate avg processing time...", flush=True)
    
    latencies = []
    result_counts = []
    
    for run in range(num_runs):
        # Time the query
        start_time = time.perf_counter()
        try:
            results = neo4j_service.get_popular_dishes_with_restriction_filter(
                restriction_names=restriction_names,
                limit=limit,
                min_ratings=1,
            )
            end_time = time.perf_counter()
            
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
            result_counts.append(len(results))
            
            print(f"   Run {run+1}/{num_runs}: {latency_ms:.2f} ms ({len(results)} dishes)", flush=True)
            
        except Exception as e:
            print(f"   ✗ Run {run+1} failed: {e}", flush=True)
            continue
    
    # Calculate overall statistics
    if not latencies:
        return {
            "error": "No successful runs",
        }
    
    results = {
        "component": "Neo4j Safety Gate Query (Multi-step Lookup)",
        "restriction_combination": restriction_names,
        "total_runs": len(latencies),
        "latency_stats": {
            "mean_ms": statistics.mean(latencies),  # Avg processing time của 1 query
            "median_ms": statistics.median(latencies),
            "min_ms": min(latencies),
            "max_ms": max(latencies),
            "std_ms": statistics.stdev(latencies) if len(latencies) > 1 else 0,
            "p95_ms": np.percentile(latencies, 95) if len(latencies) > 1 else latencies[0],
            "p99_ms": np.percentile(latencies, 99) if len(latencies) > 1 else latencies[0],
        },
        "avg_results_count": statistics.mean(result_counts) if result_counts else 0,
        "memory_usage": {
            "baseline_mb": baseline_memory,
            "peak_mb": monitor.get_memory_usage_mb(),
        },
    }
    
    # Print summary
    print(f"\n{'='*80}", flush=True)
    print("📊 Neo4j Safety Gate Query Results:", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  Avg Processing Time (Mean): {results['latency_stats']['mean_ms']:.2f} ms ({results['latency_stats']['mean_ms']/1000:.3f} s)", flush=True)
    print(f"  Median: {results['latency_stats']['median_ms']:.2f} ms ({results['latency_stats']['median_ms']/1000:.3f} s)", flush=True)
    print(f"  Min: {results['latency_stats']['min_ms']:.2f} ms | Max: {results['latency_stats']['max_ms']:.2f} ms", flush=True)
    print(f"  Std Dev: {results['latency_stats']['std_ms']:.2f} ms", flush=True)
    print(f"  P95: {results['latency_stats']['p95_ms']:.2f} ms | P99: {results['latency_stats']['p99_ms']:.2f} ms", flush=True)
    print(f"  Avg Results Count: {results['avg_results_count']:.1f} dishes", flush=True)
    print(f"  Memory: {baseline_memory:.2f} MB → {results['memory_usage']['peak_mb']:.2f} MB", flush=True)
    
    return results


def load_test_images(image_dir: Path) -> Path | None:
    """Load 1 test image đại diện from uploads directory.
    
    Args:
        image_dir: Directory containing images
        
    Returns:
        Path to single image, or None if not found
    """
    if not image_dir.exists():
        print(f"⚠️  Image directory {image_dir} not found", flush=True)
        return None
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    images = [
        img for img in image_dir.iterdir()
        if img.is_file() and img.suffix.lower() in image_extensions
    ]
    
    # Sort by name for consistency
    images.sort(key=lambda x: x.name)
    
    # Chỉ lấy image đầu tiên (1 sample đại diện)
    if images:
        return images[0]
    return None


def load_test_description(recipes_file: Path) -> str | None:
    """Load 1 test description đại diện from recipes_test.json.
    
    Ưu tiên description_expand, fallback description.
    
    Args:
        recipes_file: Path to recipes_test.json
        
    Returns:
        Single description string, or None if not found
    """
    if not recipes_file.exists():
        print(f"⚠️  Recipes file {recipes_file} not found", flush=True)
        return None
    
    try:
        with open(recipes_file, 'r', encoding='utf-8') as f:
            recipes = json.load(f)
    except Exception as e:
        print(f"✗ Failed to load recipes: {e}", flush=True)
        return None
    
    if not recipes:
        return None
    
    # Chỉ lấy recipe đầu tiên (1 sample đại diện)
    recipe = recipes[0]
    # Ưu tiên description_expand, fallback description
    desc = recipe.get('description_expand') or recipe.get('description', '')
    return desc if desc else None


def load_test_restriction_combination() -> list[str]:
    """Load 1 restriction combination đại diện from DIETARY_RESTRICTIONS.
    
    Chọn "vegetarian" vì là common use case.
    
    Returns:
        Single restriction combination list (e.g., ["vegetarian"])
    """
    restriction_names = [r["name"] for r in DIETARY_RESTRICTIONS]
    
    # Chọn "vegetarian" vì là common use case
    if "vegetarian" in restriction_names:
        return ["vegetarian"]
    
    # Fallback: no restrictions nếu không tìm thấy vegetarian
    return []


def evaluate_system_performance():
    """Main evaluation function for system performance.
    
    Single-Sample Mode: Test 1 sample đại diện cho mỗi component với nhiều runs.
    """
    
    print("="*80, flush=True)
    print(f"🚀 System Performance Evaluation - Local-first & Efficient AI", flush=True)
    print(f"Single-Sample Mode: 1 image, 1 description, 1 restriction combination", flush=True)
    print(f"Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("="*80, flush=True)
    
    monitor = ResourceMonitor()
    system_info = monitor.get_system_memory_info()
    
    print(f"\n💻 System Information:", flush=True)
    print(f"  Total RAM: {system_info['total_gb']:.2f} GB", flush=True)
    print(f"  Available RAM: {system_info['available_gb']:.2f} GB", flush=True)
    print(f"  Used RAM: {system_info['used_gb']:.2f} GB ({system_info['percent']:.1f}%)", flush=True)
    print(f"  CUDA Available: {monitor.cuda_available}", flush=True)
    print(f"  MPS Available: {monitor.mps_available}", flush=True)
    
    all_results = {
        "evaluation_date": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "evaluation_mode": "single_sample",
        "system_info": system_info,
        "components": {},
    }
    
    # ========== 1. CLIP Encoding Benchmark ==========
    print("\n" + "="*80, flush=True)
    print("STEP 1: CLIP Image Encoding Benchmark", flush=True)
    print("="*80, flush=True)
    
    # Load 1 test image từ uploads/dishes
    image_dir = PROJECT_ROOT / "uploads" / "dishes"
    test_image = load_test_images(image_dir)
    
    if not test_image:
        print("⚠️  No test images found. Creating a dummy image for testing...", flush=True)
        # Create a dummy test image
        dummy_img = PROJECT_ROOT / "temp_test_image.jpg"
        Image.new('RGB', (224, 224), color='red').save(dummy_img)
        test_image = dummy_img
    
    print(f"📸 Test Image: {test_image.name} (from {image_dir})", flush=True)
    
    try:
        clip_embedder = get_clip_embedder()
        clip_results = benchmark_clip_encoding(
            clip_embedder=clip_embedder,
            image_path=test_image,
            num_runs=10,  # 10 runs để có statistics tốt
            warmup_runs=3,
        )
        all_results["components"]["clip_encoding"] = clip_results
    except Exception as e:
        print(f"✗ CLIP benchmark failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        all_results["components"]["clip_encoding"] = {"error": str(e)}
    
    # ========== 2. Gemma Extraction Benchmark ==========
    print("\n" + "="*80, flush=True)
    print("STEP 2: Gemma 3 1B Ingredient Extraction Benchmark", flush=True)
    print("="*80, flush=True)
    
    # Load 1 test description từ recipes_test.json
    recipes_file = PROJECT_ROOT / "result" / "recipes_test.json"
    test_description = load_test_description(recipes_file)
    
    if not test_description:
        print("⚠️  No descriptions found. Using fallback description...", flush=True)
        test_description = "Vietnamese phở bò with beef, rice noodles, star anise, cinnamon, ginger, and fresh herbs"
    
    print(f"📝 Test Description: {test_description[:80]}... (from {recipes_file})", flush=True)
    
    try:
        gemma_extractor = get_gemma_extractor_ollama(preload=True)
        gemma_results = benchmark_gemma_extraction(
            gemma_extractor=gemma_extractor,
            description=test_description,
            num_runs=10,  # 10 runs để có statistics tốt
            warmup_runs=2,
        )
        all_results["components"]["gemma_extraction"] = gemma_results
    except Exception as e:
        print(f"✗ Gemma benchmark failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        all_results["components"]["gemma_extraction"] = {"error": str(e)}
    
    # ========== 3. Neo4j Safety Gate Query Benchmark ==========
    print("\n" + "="*80, flush=True)
    print("STEP 3: Neo4j Safety Gate Query Benchmark", flush=True)
    print("="*80, flush=True)
    
    # Load 1 restriction combination đại diện
    test_restrictions = load_test_restriction_combination()
    
    combo_str = ", ".join(test_restrictions) if test_restrictions else "None"
    print(f"🔒 Test Restriction Combination: [{combo_str}] (from DIETARY_RESTRICTIONS)", flush=True)
    
    try:
        neo4j_service = Neo4jService()
        neo4j_results = benchmark_neo4j_safety_gate(
            neo4j_service=neo4j_service,
            restriction_names=test_restrictions,
            num_runs=10,  # 10 runs để có statistics tốt
            limit=10,
        )
        all_results["components"]["neo4j_safety_gate"] = neo4j_results
    except Exception as e:
        print(f"✗ Neo4j benchmark failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        all_results["components"]["neo4j_safety_gate"] = {"error": str(e)}
    
    # ========== Final Summary ==========
    print("\n" + "="*80, flush=True)
    print("📊 FINAL PERFORMANCE SUMMARY", flush=True)
    print("="*80, flush=True)
    
    for component_name, component_results in all_results["components"].items():
        if "error" in component_results:
            print(f"\n❌ {component_name}: {component_results['error']}", flush=True)
            continue
        
        if "latency_stats" not in component_results:
            continue
        
        stats = component_results["latency_stats"]
        print(f"\n✅ {component_results.get('component', component_name)}:", flush=True)
        print(f"   Avg Processing Time: {stats['mean_ms']:.2f} ms ({stats['mean_ms']/1000:.3f} s)", flush=True)
        print(f"   P95: {stats['p95_ms']:.2f} ms | P99: {stats['p99_ms']:.2f} ms", flush=True)
        if "memory_usage" in component_results:
            mem = component_results["memory_usage"]
            print(f"   Memory: {mem.get('baseline_mb', 0):.2f} MB baseline, {mem.get('peak_mb', 0):.2f} MB peak", flush=True)
    
    # Save results
    output_file = PROJECT_ROOT / "result" / "system_performance_results.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Results saved to {output_file}", flush=True)
    
    # Create CSV report
    csv_file = PROJECT_ROOT / "reports" / "system_performance_report.csv"
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Component", "Device", "Avg Processing Time (ms)", "Avg Processing Time (s)",
            "Median (ms)", "Min (ms)", "Max (ms)", "Std Dev (ms)", "P95 (ms)", "P99 (ms)",
            "Baseline Memory (MB)", "Peak Memory (MB)", "Total Runs"
        ])
        
        for component_name, component_results in all_results["components"].items():
            if "error" in component_results or "latency_stats" not in component_results:
                continue
            
            stats = component_results["latency_stats"]
            mem = component_results.get("memory_usage", {})
            device = component_results.get("device", "N/A")
            
            writer.writerow([
                component_results.get("component", component_name),
                device,
                f"{stats['mean_ms']:.2f}",
                f"{stats['mean_ms']/1000:.3f}",
                f"{stats['median_ms']:.2f}",
                f"{stats['min_ms']:.2f}",
                f"{stats['max_ms']:.2f}",
                f"{stats['std_ms']:.2f}",
                f"{stats['p95_ms']:.2f}",
                f"{stats['p99_ms']:.2f}",
                f"{mem.get('baseline_mb', 0):.2f}",
                f"{mem.get('peak_mb', 0):.2f}",
                component_results.get("total_runs", 0),
            ])
    
    print(f"📄 CSV report saved to {csv_file}", flush=True)
    
    print("\n" + "="*80, flush=True)
    print(f"✅ Evaluation completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("="*80, flush=True)


if __name__ == "__main__":
    evaluate_system_performance()

