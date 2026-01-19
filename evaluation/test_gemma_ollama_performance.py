"""
Test và Benchmark GemmaExtractorOllama (Ollama)

Test hiệu năng của GemmaExtractorOllama với 1 description đại diện,
đo latency và resource consumption tương tự system_performance_evaluation.py.
"""

import json
import sys
import os
import time
import statistics
from pathlib import Path
from typing import Any
from datetime import datetime

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import psutil
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Fix encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Force unbuffered output
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

# Import directly from file to avoid torch dependency in __init__.py
try:
    # Import directly from the module file, not through __init__.py
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gemma_extractor_ollama",
        PROJECT_ROOT / "src" / "services" / "gemma_extractor_ollama.py"
    )
    if spec and spec.loader:
        gemma_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gemma_module)
        GemmaExtractorOllama = gemma_module.GemmaExtractorOllama
        get_gemma_extractor_ollama = gemma_module.get_gemma_extractor_ollama
        OLLAMA_AVAILABLE = True
        OLLAMA_ERROR = None
    else:
        raise ImportError("Could not load gemma_extractor_ollama module")
except ImportError as e:
    OLLAMA_AVAILABLE = False
    OLLAMA_ERROR = str(e)
    GemmaExtractorOllama = None  # type: ignore
    get_gemma_extractor_ollama = None  # type: ignore
except Exception as e:
    OLLAMA_AVAILABLE = False
    OLLAMA_ERROR = str(e)
    GemmaExtractorOllama = None  # type: ignore
    get_gemma_extractor_ollama = None  # type: ignore


class ResourceMonitor:
    """Monitor system resource usage (RAM/GPU)."""
    
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        if TORCH_AVAILABLE:
            self.cuda_available = torch.cuda.is_available()
            self.mps_available = torch.backends.mps.is_available()
        else:
            self.cuda_available = False
            self.mps_available = False
    
    def get_memory_usage_mb(self) -> float:
        """Get current memory usage in MB."""
        return self.process.memory_info().rss / (1024 * 1024)
    
    def get_gpu_memory_mb(self) -> dict[str, float] | None:
        """Get GPU memory usage in MB if available."""
        if not TORCH_AVAILABLE or not self.cuda_available:
            return None
        
        gpu_stats = {}
        try:
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / (1024 * 1024)
                reserved = torch.cuda.memory_reserved(i) / (1024 * 1024)
                gpu_stats[f"cuda:{i}"] = {
                    "allocated_mb": allocated,
                    "reserved_mb": reserved,
                }
        except Exception:
            return None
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


def benchmark_gemma_ollama_extraction(
    extractor: Any,  # GemmaExtractorOllama (imported conditionally)
    description: str,
    num_runs: int = 10,
    warmup_runs: int = 2,
    debug: bool = False,
) -> dict[str, Any]:
    """Benchmark GemmaExtractorOllama ingredient extraction latency.
    
    Tests 1 description đại diện với nhiều runs để có statistics đáng tin cậy.
    Avg processing time của 1 description = mean latency từ tất cả runs.
    
    Args:
        extractor: GemmaExtractorOllama instance
        description: Single dish description to test
        num_runs: Number of test runs (default: 10 for good statistics)
        warmup_runs: Number of warmup runs (excluded from stats)
        debug: If True, print full traceback for debugging
        
    Returns:
        Dictionary with latency statistics and resource usage
    """
    print("\n" + "="*80, flush=True)
    print("🧠 Benchmarking GemmaExtractorOllama (Ollama)", flush=True)
    print("="*80, flush=True)
    
    monitor = ResourceMonitor()
    
    # Measure baseline memory (before model check)
    baseline_memory_before = monitor.get_memory_usage_mb()
    baseline_gpu = monitor.get_gpu_memory_mb()
    
    print(f"\n📊 Memory before model check: {baseline_memory_before:.2f} MB", flush=True)
    if baseline_gpu:
        for device, stats in baseline_gpu.items():
            print(f"   GPU {device}: {stats['allocated_mb']:.2f} MB allocated", flush=True)
    
    # Check model availability (Ollama doesn't load model into Python process)
    print(f"\n🔧 Checking model availability...", flush=True)
    
    try:
        extractor._check_model_availability()
        baseline_memory_after = monitor.get_memory_usage_mb()
        baseline_gpu_after = monitor.get_gpu_memory_mb()
        
        device_str = extractor.device  # Use property
        print(f"✓ Model available on Ollama server", flush=True)
        print(f"📊 Memory after model check: {baseline_memory_after:.2f} MB", flush=True)
        print(f"   Memory used by Python process: {baseline_memory_after - baseline_memory_before:.2f} MB", flush=True)
        if baseline_gpu_after:
            for device, stats in baseline_gpu_after.items():
                print(f"   GPU {device}: {stats['allocated_mb']:.2f} MB allocated", flush=True)
    except ConnectionError as e:
        error_msg = str(e)
        print(f"✗ Failed to connect to Ollama server: {error_msg}", flush=True)
        
        if debug:
            import traceback
            traceback.print_exc()
        
        print(f"\nTo start Ollama server:", flush=True)
        print(f"  1. Install Ollama: https://ollama.ai/download", flush=True)
        print(f"  2. Start server: ollama serve (usually runs automatically)", flush=True)
        print(f"  3. Pull model: ollama pull gemma3:1b", flush=True)
        
        return {
            "error": f"Failed to connect to Ollama server: {error_msg}",
            "device": extractor.device if hasattr(extractor, 'device') else "unknown",
        }
    except ValueError as e:
        error_msg = str(e)
        print(f"✗ Model not available: {error_msg}", flush=True)
        
        if debug:
            import traceback
            traceback.print_exc()
        
        print(f"\nTo pull the model:", flush=True)
        print(f"  ollama pull gemma3:1b", flush=True)
        
        return {
            "error": f"Model not available: {error_msg}",
            "device": extractor.device if hasattr(extractor, 'device') else "unknown",
        }
    except Exception as e:
        print(f"✗ Failed to check model: {type(e).__name__}: {e}", flush=True)
        if debug:
            import traceback
            traceback.print_exc()
        return {
            "error": f"Failed to check model: {type(e).__name__}: {e}",
            "device": extractor.device if hasattr(extractor, 'device') else "unknown",
        }
    
    desc_preview = description[:80] + "..." if len(description) > 80 else description
    print(f"\n📝 Test Description: {desc_preview}", flush=True)
    print(f"⏱️  Running {num_runs} runs (after {warmup_runs} warmup runs) to calculate avg processing time...", flush=True)
    
    # Warmup runs
    if warmup_runs > 0:
        print(f"\n🔥 Warming up with {warmup_runs} runs...", flush=True)
        for i in range(warmup_runs):
            try:
                _ = extractor.extract_from_description(description)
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
            result = extractor.extract_from_description(description)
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
            "device": extractor.device if hasattr(extractor, 'device') else "unknown",
        }
    
    peak_memory = monitor.get_memory_usage_mb()
    
    device_str = extractor.device  # Use property
    
    results = {
        "component": "GemmaExtractorOllama (Ollama)",
        "backend": "ollama",
        "device": device_str,
        "model": extractor._model,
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
            "baseline_before_mb": baseline_memory_before,
            "baseline_after_mb": baseline_memory_after,
            "python_process_memory_mb": baseline_memory_after - baseline_memory_before,
            "peak_mb": peak_memory,
        },
        "gpu_memory": baseline_gpu_after,
    }
    
    # Print summary
    print(f"\n{'='*80}", flush=True)
    print("📊 GemmaExtractorOllama Results:", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"  Avg Processing Time (Mean): {results['latency_stats']['mean_ms']:.2f} ms ({results['latency_stats']['mean_ms']/1000:.3f} s)", flush=True)
    print(f"  Median: {results['latency_stats']['median_ms']:.2f} ms ({results['latency_stats']['median_ms']/1000:.3f} s)", flush=True)
    print(f"  Min: {results['latency_stats']['min_ms']:.2f} ms | Max: {results['latency_stats']['max_ms']:.2f} ms", flush=True)
    print(f"  Std Dev: {results['latency_stats']['std_ms']:.2f} ms", flush=True)
    print(f"  P95: {results['latency_stats']['p95_ms']:.2f} ms | P99: {results['latency_stats']['p99_ms']:.2f} ms", flush=True)
    print(f"  Memory - Before: {baseline_memory_before:.2f} MB | After check: {baseline_memory_after:.2f} MB | Peak: {peak_memory:.2f} MB", flush=True)
    print(f"  Python Process Memory: {results['memory_usage']['python_process_memory_mb']:.2f} MB", flush=True)
    if baseline_gpu_after:
        for device, stats in baseline_gpu_after.items():
            print(f"  GPU {device}: {stats['allocated_mb']:.2f} MB", flush=True)
    
    return results


def test_gemma_ollama(debug: bool = False):
    """Main test function for GemmaExtractorOllama.
    
    Args:
        debug: If True, print full traceback for debugging
    """
    
    print("="*80, flush=True)
    print(f"🧪 Testing GemmaExtractorOllama (Ollama)", flush=True)
    if debug:
        print(f"🐛 Debug mode: ON (full traceback enabled)", flush=True)
    print(f"Started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("="*80, flush=True)
    
    # Check if ollama is available
    if not OLLAMA_AVAILABLE:
        print(f"\n❌ ollama not available!", flush=True)
        print(f"Error: {OLLAMA_ERROR}", flush=True)
        print(f"\nTo install ollama:", flush=True)
        print(f"  pip install ollama", flush=True)
        print(f"\nAlso make sure Ollama server is installed:", flush=True)
        print(f"  https://ollama.ai/download", flush=True)
        return
    
    print(f"✓ ollama Python package available", flush=True)
    
    monitor = ResourceMonitor()
    system_info = monitor.get_system_memory_info()
    
    print(f"\n💻 System Information:", flush=True)
    print(f"  Total RAM: {system_info['total_gb']:.2f} GB", flush=True)
    print(f"  Available RAM: {system_info['available_gb']:.2f} GB", flush=True)
    print(f"  Used RAM: {system_info['used_gb']:.2f} GB ({system_info['percent']:.1f}%)", flush=True)
    print(f"  CUDA Available: {monitor.cuda_available}", flush=True)
    print(f"  MPS Available: {monitor.mps_available}", flush=True)
    
    # Load test description
    print(f"\n📝 Loading test description...", flush=True)
    recipes_file = PROJECT_ROOT / "evaluation" / "recipes_test.json"
    test_description = load_test_description(recipes_file)
    
    if not test_description:
        print("⚠️  No descriptions found. Using fallback description...", flush=True)
        test_description = (
            "Vietnamese phở bò with beef, rice noodles, star anise, "
            "cinnamon, ginger, and fresh herbs like cilantro and basil"
        )
    
    desc_preview = test_description[:80] + "..." if len(test_description) > 80 else test_description
    print(f"✓ Test Description: {desc_preview}", flush=True)
    print(f"  Source: {recipes_file}", flush=True)
    
    # Initialize extractor
    print(f"\n🔧 Initializing GemmaExtractorOllama...", flush=True)
    try:
        # Import directly to avoid torch dependency in __init__.py
        from src.services.gemma_extractor_ollama import GemmaExtractorOllama, get_gemma_extractor_ollama
        
        extractor = get_gemma_extractor_ollama(preload=False)  # Check model availability manually
        print(f"✓ Extractor initialized", flush=True)
        print(f"  Model: {extractor._model}", flush=True)
        print(f"  Base URL: {extractor._base_url}", flush=True)
    except ConnectionError as e:
        print(f"\n❌ Cannot connect to Ollama server!", flush=True)
        print(f"Error: {e}", flush=True)
        print(f"\nTo start Ollama server:", flush=True)
        print(f"  1. Install Ollama: https://ollama.ai/download", flush=True)
        print(f"  2. Start server: ollama serve (usually runs automatically)", flush=True)
        print(f"  3. Pull model: ollama pull gemma3:1b", flush=True)
        if debug:
            import traceback
            traceback.print_exc()
        return
    except ValueError as e:
        error_msg = str(e)
        if "not found locally" in error_msg.lower():
            print(f"\n❌ Model not found!", flush=True)
            print(f"Error: {error_msg}", flush=True)
            print(f"\nTo pull the model:", flush=True)
            print(f"  ollama pull gemma3:1b", flush=True)
        else:
            print(f"\n❌ Failed to initialize extractor: {error_msg}", flush=True)
        if debug:
            import traceback
            traceback.print_exc()
        return
    except ImportError as e:
        print(f"\n❌ Import error: {e}", flush=True)
        if debug:
            import traceback
            traceback.print_exc()
        return
    except Exception as e:
        print(f"\n❌ Failed to initialize extractor: {type(e).__name__}: {e}", flush=True)
        if debug:
            import traceback
            traceback.print_exc()
        return
    
    # Run benchmark
    print(f"\n{'='*80}", flush=True)
    print("Starting Benchmark...", flush=True)
    print(f"{'='*80}", flush=True)
    
    try:
        results = benchmark_gemma_ollama_extraction(
            extractor=extractor,
            description=test_description,
            num_runs=10,  # 10 runs để có statistics tốt
            warmup_runs=2,
            debug=debug,
        )
        
        if "error" in results:
            error_msg = results['error']
            print(f"\n❌ Benchmark failed: {error_msg}", flush=True)
            return
        
        # Save results
        output_file = PROJECT_ROOT / "evaluation" / "gemma_ollama_performance_results.json"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        full_results = {
            "evaluation_date": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "backend": "ollama",
            "system_info": system_info,
            "test_description": test_description,
            "results": results,
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(full_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Results saved to {output_file}", flush=True)
        
        # Print final summary
        print(f"\n{'='*80}", flush=True)
        print("📊 FINAL SUMMARY", flush=True)
        print(f"{'='*80}", flush=True)
        print(f"  Component: {results['component']}", flush=True)
        print(f"  Device: {results['device']}", flush=True)
        print(f"  Model: {results['model']}", flush=True)
        print(f"  Avg Processing Time: {results['latency_stats']['mean_ms']:.2f} ms ({results['latency_stats']['mean_ms']/1000:.3f} s)", flush=True)
        print(f"  Median: {results['latency_stats']['median_ms']:.2f} ms", flush=True)
        print(f"  P95: {results['latency_stats']['p95_ms']:.2f} ms | P99: {results['latency_stats']['p99_ms']:.2f} ms", flush=True)
        print(f"  Python Process Memory: {results['memory_usage']['python_process_memory_mb']:.2f} MB", flush=True)
        print(f"  Peak Memory: {results['memory_usage']['peak_mb']:.2f} MB", flush=True)
        print(f"  Total Runs: {results['total_runs']}", flush=True)
        
        print(f"\n{'='*80}", flush=True)
        print(f"✅ Test completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        print("="*80, flush=True)
        
    except KeyboardInterrupt:
        print(f"\n⚠️  Benchmark interrupted by user", flush=True)
        return
    except Exception as e:
        print(f"\n❌ Benchmark failed: {type(e).__name__}: {e}", flush=True)
        if debug:
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    # Support command-line arguments for debug mode
    debug_mode = "--debug" in sys.argv or "-d" in sys.argv
    test_gemma_ollama(debug=debug_mode)
