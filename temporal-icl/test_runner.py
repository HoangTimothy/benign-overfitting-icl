"""Causal masking and end-to-end CPU contract."""
import json
from types import SimpleNamespace
import pytest
import torch

import run
from plot_results import summarize


def test_tracking_reuses_id_without_persisting_credentials(tmp_path,monkeypatch):
    calls = []
    monkeypatch.setenv("WANDB_PROJECT","temporal-test")
    monkeypatch.setenv("WANDB_API_KEY","test-only")
    monkeypatch.setitem(run.sys.modules,"wandb",SimpleNamespace(init=lambda **kw: calls.append(kw)))
    run.track({"rho":.9},tmp_path)
    run.track({"rho":.9},tmp_path)
    assert calls[0]==calls[1]
    assert calls[0]["resume"]=="allow"
    assert "test-only" not in repr(calls)


def test_garg_mask_hides_current_and_future_labels():
    model = run.GargModel(dict(dim=3,context=4,width=8,layers=1,heads=2)).eval()
    x,y,q = torch.randn(2,4,3),torch.randn(2,4),torch.randn(2,3)
    modified = y.clone()
    modified[:,2:] += 100
    with torch.no_grad():
        first = model(x,y,q,prefix=True)
        second = model(x,modified,q,prefix=True)
    torch.testing.assert_close(first[:,:3],second[:,:3],rtol=0,atol=0)


def test_train_resume_and_heldout(tmp_path,monkeypatch):
    monkeypatch.setattr(run.signal,"signal",lambda *_: None)
    out = tmp_path/"run"
    argv = ["run.py","train","--output",str(out),"--device","cpu","--steps","2",
            "--dim","3","--context","3","--width","8","--heads","2","--layers","1",
            "--batch","2","--eval-tasks","4","--eval-rhos",".9","--eval-couplings","0",".9",
            "--rho",".9","--coupling",".9"]
    monkeypatch.setattr(run.sys,"argv",argv)
    assert run.main()==0
    latest = out/"latest.pt"
    modified = latest.stat().st_mtime_ns
    monkeypatch.setattr(run.sys,"argv",argv+["--resume"])
    assert run.main()==0
    assert latest.stat().st_mtime_ns==modified
    result = summarize(out,1,2,.9)
    assert result["arms"][0]["auc_by_seed"][0]>=0
    with pytest.raises(ValueError):
        summarize(out,0,2,.9)
    held = tmp_path/"held"
    monkeypatch.setattr(run.sys,"argv",["run.py","evaluate","--run",str(out),
        "--output",str(held),"--eval-seed","90001","--device","cpu"])
    assert run.main()==0
    assert len(list(held.glob("metrics-*.npz")))==3
    assert json.loads((held/"config.json").read_text())["evaluation"]=="held-out"
