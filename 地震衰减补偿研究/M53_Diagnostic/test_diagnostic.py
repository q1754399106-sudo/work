import json, sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from m53_train import build_m53_model, evaluate_checkpoint_on_split, train_m53_single_run
from metrics_jointq import evaluate_joint_section
from physics_jointq import compute_cumulative_tstar
from m53_datasets import generate_time_ood_probe_72

torch.set_num_threads(2)
NAME = "M53_QOnly_PhysTime_G"
STOP = NAME + "_StopDecoder"

def config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

def data(tmp_path, start):
    rng = np.random.default_rng(5)
    obs = rng.normal(size=(1,64,16)).astype("float32")
    b = np.full_like(obs, 2.)
    file = tmp_path / "probe.npz"
    np.savez(file, D_obs=obs, D_sta=obs*.9, beta_true=b, anom_mask=np.zeros_like(obs),
             tstar_true=(compute_cumulative_tstar(b[0]/100,.004)[None]+start/50).astype("float32"),
             t_start_s=start)
    file.with_name("probe_meta.json").write_text(json.dumps([dict(t_start_s=start)]))
    return file

def test_decoder():
    torch.manual_seed(1)
    x = torch.randn(1,8,64,16)
    m, alt = build_m53_model(NAME), build_m53_model(STOP)
    alt.load_state_dict(m.state_dict())
    a, b = m(x), alt(x)
    for k in ["d_hat", "beta_hat", "tstar_hat"]:
        torch.testing.assert_close(a[k], b[k])
    for model, out in [(m,a),(alt,b)]:
        out["beta_hat"].mean().backward()
        assert (model.up0.weight.grad is None) == (model is alt)
        assert model.stem[0].weight.grad.abs().sum() > 0
    alt.zero_grad(set_to_none=True)
    alt(x)["d_hat"].square().mean().backward()
    assert alt.up0.weight.grad.abs().sum() > 0

@pytest.mark.parametrize("start",[0.,.256])
def test_time(start):
    x = torch.randn(1,8,64,16)
    m = build_m53_model(NAME)
    out = m(x,t_start_s=start)
    expected = start*out["beta_hat"][:,:1]/100
    torch.testing.assert_close(out["tstar_hat"]-out["tstar_window_hat"],expected.expand_as(out["tstar_hat"]))
    signal = x[0,0].numpy()
    beta = np.full_like(signal,2.)
    a = evaluate_joint_section(signal*.99,beta+1,signal,beta,signal,t_start_s=start)
    t = np.arange(64)*.004
    assert a["tstar_absolute_rmse_ms"] == pytest.approx(10*np.sqrt(np.mean((t+start)**2)))
    assert a["tstar_window_rmse_ms"] == pytest.approx(10*np.sqrt(np.mean(t**2)))

def test_pipeline(tmp_path):
    cfg = config()
    cfg["training"]["epochs"] = 1
    cfg["training"]["diagnose_gradients"] = True
    path = data(tmp_path,0.)
    cp = tmp_path / "test.pt"
    report = train_m53_single_run("test", STOP, path,path,cp,tmp_path/"test.json",cfg,42,"cpu")
    assert report["best_epoch"] == 1
    assert abs(report["history"][0]["first_batch_shared_grad_cosine"]) <= 1.00001
    path = data(tmp_path,.256)
    result = evaluate_checkpoint_on_split(cp,path,cfg,device_str="cpu",compare_aci=True)
    assert result["t_start_s"] == .256
    for k in ["aci_pred_snr_db","aci_oracle_snr_db","snr_full"]:
        assert np.isfinite(result["overall"][k])
    with pytest.raises(ValueError,match="window start"):
        evaluate_checkpoint_on_split(cp,path,cfg,device_str="cpu",t_start_s=0.)
    with pytest.raises(ValueError,match="zero-origin"):
        train_m53_single_run("bad", STOP,path,path,tmp_path/"bad.pt",tmp_path/"bad.json",cfg,42,"cpu")

def test_generated_shift(tmp_path):
    cfg = config()
    cfg.update(resolved_cache_dir=str(tmp_path), resolved_shared_data_dir=str(tmp_path),
               resolved_m52_cache_dir=str(tmp_path))
    sc = cfg["dataset_splits"]["time_ood_scenarios"][-1]
    sc.update(nt=128, nx=48)
    cfg["dataset_splits"]["time_ood_scenarios"] = [sc]
    result = generate_time_ood_probe_72(cfg)
    assert not result["zero_overlap_verified"]
    with np.load(result["scenarios"][sc["name"]]["npz"]) as z:
        np.testing.assert_allclose(z["tstar_true"], z["tstar_window_true"] +
                                   .256*z["beta_true"][:,:1]/100, atol=1e-8)
