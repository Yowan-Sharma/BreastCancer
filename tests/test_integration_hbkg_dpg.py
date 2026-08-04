import os
import yaml
import pytest
import numpy as np
from pipeline.train_ieee_pipeline import run_full_ieee_pipeline


def test_pipeline_khgt_dpg_enabled(tmp_path):
    cfg_path = str(tmp_path / "config_khgt_enabled.yaml")
    with open("./config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    cfg["hbkg"]["enabled"] = True
    cfg["hbkg"]["dynamic_patient_graph"] = True
    cfg["hbkg"]["khgt"]["enabled"] = True
    cfg["cbre"]["epochs"] = 5  # Fast execution for tests

    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)

    res = run_full_ieee_pipeline(config_path=cfg_path)
    assert "cv_results" in res
    assert res["cv_results"]["cv_macro_f1"] > 0.40
    assert "report_path" in res


def test_pipeline_dpg_enabled_khgt_disabled(tmp_path):
    cfg_path = str(tmp_path / "config_dpg_enabled.yaml")
    with open("./config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    cfg["hbkg"]["enabled"] = True
    cfg["hbkg"]["dynamic_patient_graph"] = True
    cfg["hbkg"]["khgt"]["enabled"] = False
    cfg["cbre"]["epochs"] = 5

    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)

    res = run_full_ieee_pipeline(config_path=cfg_path)
    assert "cv_results" in res
    assert res["cv_results"]["cv_macro_f1"] > 0.40


def test_pipeline_hbkg_static_mode(tmp_path):
    cfg_path = str(tmp_path / "config_static_hbkg.yaml")
    with open("./config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    cfg["hbkg"]["enabled"] = True
    cfg["hbkg"]["dynamic_patient_graph"] = False
    cfg["cbre"]["epochs"] = 5

    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)

    res = run_full_ieee_pipeline(config_path=cfg_path)
    assert "cv_results" in res
    assert res["cv_results"]["cv_macro_f1"] > 0.40


def test_pipeline_graph_disabled_baseline(tmp_path):
    cfg_path = str(tmp_path / "config_graph_disabled.yaml")
    with open("./config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    cfg["hbkg"]["enabled"] = False
    cfg["cbre"]["epochs"] = 5

    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)

    res = run_full_ieee_pipeline(config_path=cfg_path)
    assert "cv_results" in res
    assert res["cv_results"]["cv_macro_f1"] > 0.40
