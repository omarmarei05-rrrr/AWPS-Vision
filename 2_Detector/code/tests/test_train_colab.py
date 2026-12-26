from training.train_colab import cumulative_cu


def test_cumulative_cu_skips_unreadable(tmp_path):
    p = tmp_path / "compute_log.csv"
    p.write_text("run_id,cu_used\na,1.5\nb,?\nc,\nd,2.25\n", encoding="utf-8")
    assert cumulative_cu(p) == 3.75
    assert cumulative_cu(tmp_path / "missing.csv") == 0.0
