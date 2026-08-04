import os
import time
import tracemalloc
import yaml
import pandas as pd
from typing import Dict, Any
from pipeline.train_ieee_pipeline import run_full_ieee_pipeline

def benchmark_configuration(name: str, config_overrides: Dict[str, Any], temp_cfg_path: str) -> Dict[str, Any]:
    print(f"\n==================================================")
    print(f"Benchmarking Configuration: {name}")
    print(f"==================================================")

    # Read base config
    with open("./config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # Fast benchmark epochs
    if "cbre" not in cfg:
        cfg["cbre"] = {}
    cfg["cbre"]["epochs"] = 50

    # Apply overrides
    for section, val in config_overrides.items():
        if isinstance(val, dict) and section in cfg and isinstance(cfg[section], dict):
            cfg[section].update(val)
        else:
            cfg[section] = val

    os.makedirs(os.path.dirname(temp_cfg_path), exist_ok=True)
    with open(temp_cfg_path, "w") as f:
        yaml.dump(cfg, f)

    # Start memory and time tracking
    tracemalloc.reset_peak()
    tracemalloc.start()
    start_time = time.time()

    # Run full pipeline with overridden config
    results = run_full_ieee_pipeline(config_path=temp_cfg_path)

    elapsed_time = time.time() - start_time
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mem_mb = peak_mem / (1024 * 1024)

    res_dict = {
        "Configuration": name,
        "Accuracy": float(results["cv_results"]["cv_accuracy"]),
        "Macro_F1": float(results["cv_results"]["cv_macro_f1"]),
        "Weighted_F1": float(results["cv_results"]["cv_f1_score"]),
        "ROC_AUC": float(results["cv_results"]["cv_roc_auc"]),
        "Brier_Score": float(results["reliability_metrics"]["brier_score"]),
        "ECE_Score": float(results["reliability_metrics"]["ece_score"]),
        "Runtime_Seconds": float(elapsed_time),
        "Peak_Memory_MB": float(peak_mem_mb)
    }

    print(f"\n📊 [{name}] Result Summary:")
    print(f"   Accuracy:     {res_dict['Accuracy']*100:.2f}%")
    print(f"   Macro F1:     {res_dict['Macro_F1']:.4f}")
    print(f"   Weighted F1:  {res_dict['Weighted_F1']:.4f}")
    print(f"   ROC-AUC:      {res_dict['ROC_AUC']:.4f}")
    print(f"   ECE Score:    {res_dict['ECE_Score']:.4f}")
    print(f"   Brier Score:  {res_dict['Brier_Score']:.4f}")
    print(f"   Runtime:      {res_dict['Runtime_Seconds']:.2f} s")
    print(f"   Peak Memory:  {res_dict['Peak_Memory_MB']:.2f} MB")

    return res_dict

def run_all_hbkg_benchmarks():
    temp_dir = "./output/data/temp_configs"
    os.makedirs(temp_dir, exist_ok=True)

    benchmark_configs = [
        ("Original Baseline (w/o HBKG)", {"hbkg": {"enabled": False}}, os.path.join(temp_dir, "cfg_baseline.yaml")),
        ("Framework + HBKG (Full Sparse Masked, Dim=16)", {"hbkg": {"enabled": True, "use_sparse_masking": True, "embedding_dim": 16}}, os.path.join(temp_dir, "cfg_hbkg_sparse_16.yaml")),
        ("Framework + HBKG (Dense Unmasked, Dim=16)", {"hbkg": {"enabled": True, "use_sparse_masking": False, "embedding_dim": 16}}, os.path.join(temp_dir, "cfg_hbkg_dense_16.yaml")),
        ("Framework + HBKG (Sparse Masked, Dim=8)", {"hbkg": {"enabled": True, "use_sparse_masking": True, "embedding_dim": 8}}, os.path.join(temp_dir, "cfg_hbkg_sparse_8.yaml")),
        ("Framework + HBKG (Sparse Masked, Dim=32)", {"hbkg": {"enabled": True, "use_sparse_masking": True, "embedding_dim": 32}}, os.path.join(temp_dir, "cfg_hbkg_sparse_32.yaml"))
    ]

    all_results = []
    for name, overrides, path in benchmark_configs:
        res = benchmark_configuration(name, overrides, path)
        all_results.append(res)

    df_results = pd.DataFrame(all_results)
    out_csv = "./output/data/hbkg_benchmark_comparison_results.csv"
    os.makedirs("./output/data", exist_ok=True)
    df_results.to_csv(out_csv, index=False)

    print(f"\n==================================================")
    print(f"✅ HBKG Benchmarking Suite Completed Successfully!")
    print(f"📄 Summary Report saved to: {out_csv}")
    print(f"==================================================")
    print(df_results.to_string(index=False))

if __name__ == "__main__":
    run_all_hbkg_benchmarks()
