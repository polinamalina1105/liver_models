"""Быстрые офлайн тесты логики (без загрузки ImageNet и настоящего MSD)."""
from __future__ import annotations
import csv
import json
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# Никаких сторонних загрузок. Фальшивые зависимости нужны только для проверки
# маршрутизации тензоров, генерации фолдов и расчёта метрик на CPU.
if "nibabel" not in sys.modules:
    try:
        import nibabel
    except ImportError:
        sys.modules["nibabel"]=types.ModuleType("nibabel")

class FakeFeatureInfo:
    def channels(self):
        return [8,16,24,32,40]
    def reduction(self):
        return [2,4,8,16,32]

class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_info=FakeFeatureInfo()
        self.convs=nn.ModuleList([nn.Conv2d(3,c,1) for c in self.feature_info.channels()])
    def forward(self,x):
        return [layer(F.avg_pool2d(x,2**(i+1))) for i,layer in enumerate(self.convs)]

fake_timm=types.ModuleType("timm")
fake_timm.create_model=lambda *args,**kwargs: FakeEncoder()
sys.modules["timm"]=fake_timm

from core.config import fold_lists, read_json
from core.data import normalize_input, prepare_input
from core.losses import compute_loss
from core.metrics import MetricsCollector, remove_tumor_without_parenchyma
from core.models import create_model
from prepare_dataset import make_folds
import evaluate_test
from evaluate_report import resolve_device, should_skip_completed_report
from pipeline import should_run_calibration, should_skip_completed_run
from view_masks import make_overlay

class SmokeTests(unittest.TestCase):
    def test_auto_device_prefers_cuda_and_falls_back_to_cpu(self):
        with patch("evaluate_report.torch.cuda.is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), "cuda")
        with patch("evaluate_report.torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), "cpu")
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")

    def test_completed_pipeline_is_skipped_unless_explicitly_overwritten(self):
        from core.config import digest_json, write_json
        config={"data_dir":"data"}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            write_json(root/"experiment_config.json",config)
            write_json(root/"pipeline_completed.json",{
                "experiment_id":"test",
                "config_sha256":digest_json(config),
            })
            self.assertTrue(should_skip_completed_run(root,config,overwrite=False))
            self.assertFalse(should_skip_completed_run(root,config,overwrite=True))
            with self.assertRaises(ValueError):
                should_skip_completed_run(root,{"data_dir":"moved"},overwrite=False)

    def test_existing_calibration_is_not_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            outputs=[Path(d)/"thresholds.csv",Path(d)/"best_threshold.json"]
            self.assertTrue(should_run_calibration(outputs,overwrite=False))
            outputs[0].write_text("saved",encoding="utf-8")
            with self.assertRaises(FileExistsError):
                should_run_calibration(outputs,overwrite=False)
            outputs[1].write_text("saved",encoding="utf-8")
            self.assertFalse(should_run_calibration(outputs,overwrite=False))
            self.assertTrue(should_run_calibration(outputs,overwrite=True))

    def test_completed_report_needs_explicit_overwrite_or_new_id(self):
        from core.config import write_json
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            self.assertFalse(should_skip_completed_report(root,"inputs-a",overwrite=False))
            (root/"partial.csv").write_text("partial",encoding="utf-8")
            with self.assertRaises(FileExistsError):
                should_skip_completed_report(root,"inputs-a",overwrite=False)
            self.assertFalse(should_skip_completed_report(root,"inputs-a",overwrite=True))
            (root/"partial.csv").unlink()
            write_json(root/"evaluation_completed.json",{"input_fingerprint":"inputs-a"})
            self.assertTrue(should_skip_completed_report(root,"inputs-a",overwrite=False))
            with self.assertRaises(ValueError):
                should_skip_completed_report(root,"inputs-b",overwrite=False)

    def test_mask_overlay_uses_report_colors(self):
        import numpy as np
        mask=torch.tensor([[0,1,2]]).numpy()
        overlay=make_overlay(mask)
        self.assertTrue((overlay[0,0] == 0).all())
        np.testing.assert_allclose(overlay[0,1],(0.10,0.90,0.25,0.48))
        np.testing.assert_allclose(overlay[0,2],(1.0,0.16,0.18,0.72))

    def test_three_folds_keep_test_intact(self):
        old=read_json(ROOT/"dataset_index"/"split.json")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            shutil.copy(ROOT/"dataset_index"/"split.json",p/"split.json")
            with (p/"slices_checkpoint.csv").open("w",encoding="utf-8",newline="") as f:
                w=csv.writer(f)
                w.writerow(("patient_id","slice_z","liver_total_px","tumor_px"))
                for i,pid in enumerate(old["train"]+old["val"]+old["test"]):
                    w.writerow((pid,0,100,i*17 if i%9 else 0))
            make_folds(p,seed=42)
            j=read_json(p/"folds3.json")
            self.assertEqual(sorted(j["test"]),sorted(old["test"]))
            self.assertEqual([len(f) for f in j["folds"]],[37]*3)
            for fold in (1,2,3):
                train,val,test,digest=fold_lists(p/"folds3.json",fold)
                self.assertEqual((len(train),len(val),len(test)),(74,37,20))
                self.assertFalse(set(train)&set(val))
                self.assertFalse(set(test)&(set(train)|set(val)))
            # Второй запуск не должен пересоздавать уже зафиксированные фолды
            before=(p/"folds3.json").read_bytes()
            make_folds(p,seed=999)
            self.assertEqual((p/"folds3.json").read_bytes(),before)

    def test_input_and_loss(self):
        import numpy as np
        vol=np.random.default_rng(42).random((4,32,32)).astype(np.float16)
        x=normalize_input(prepare_input(vol,0,3))
        self.assertEqual(tuple(x.shape),(3,32,32))
        self.assertTrue(torch.equal(prepare_input(vol,0,3)[0],prepare_input(vol,0,3)[1]))
        logits=torch.randn(2,3,32,32,requires_grad=True)
        target=torch.randint(0,3,(2,32,32))
        loss,_=compute_loss(logits,target,torch.tensor([.5,1.,3.]))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_postprocess_and_metrics(self):
        mask=torch.tensor([[[0,2,2],[0,0,0],[0,0,0]],
                           [[1,2,2],[0,0,0],[0,0,0]]])
        corrected=remove_tumor_without_parenchyma(mask,1)
        self.assertFalse((corrected[0]==2).any().item())
        self.assertEqual((corrected[1]==2).sum().item(),2)
        collector=MetricsCollector(["a"])
        collector.update(corrected,mask,["a","a"])
        result=collector.summary()
        self.assertEqual(result["n_tumor_patients"],1)
        self.assertTrue(0<=result["tumor_macro_dice"]<=1)

    def test_report_unetpp_encoders_and_rejects_other_architectures(self):
        torch.set_num_threads(1)
        for encoder in ("resnet50", "densenet201", "efficientnet_b4", "convnextv2_nano"):
            model=create_model("unetpp", encoder, pretrained=False)
            # 64x64 avoids tiny GroupNorm spatial tensors
            x=torch.rand(1,3,64,64,requires_grad=True)
            out=model(x)
            self.assertEqual(tuple(out.shape),(1,3,64,64))
            out.mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all().item())
        with self.assertRaises(ValueError):
            create_model("unet", "resnet50", pretrained=False)
        with self.assertRaises(ValueError):
            create_model("unetpp", "lowformer_b0", pretrained=False)

    def test_evaluate_one_model_cpu_synthetic(self):
        import numpy as np
        from unittest.mock import patch
        from core.config import fold_lists, file_sha256
        from core.data import SliceRecord
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            model_dir=root/"models"
            run=model_dir/"resnet50"/"fold_1"
            run.mkdir(parents=True)
            folds_file=ROOT/"dataset_index"/"folds3.json"
            _,_,test_ids,_=fold_lists(folds_file,1)
            config={"architecture":"unetpp","image_size":64,"hu_window":[-100.,200.],
                    "context_slices":3,"val_batch_size":2,"data_dir":"dummy","index_dir":"dummy"}
            model=create_model("unetpp","resnet50",False)
            _,_,_,split_hash=fold_lists(folds_file,1)
            torch.save({"model":model.state_dict(),"epoch":1,"encoder":"resnet50",
                        "encoder_timm_name":"resnet50.a1_in1k","fold":1,"architecture":"unetpp",
                        "fold_sha256":file_sha256(folds_file),"split_hash":split_hash,
                        "config":config},run/"best_model.pth")
            fake_index={p:[SliceRecord(p,z,1) for z in range(2)] for p in test_ids}
            def fake_volume(pid,paths,index,size,hu):
                image=np.full((2,64,64),.5,dtype=np.float16)
                mask=np.zeros((2,64,64),dtype=np.uint8)
                mask[:,16:48,16:48]=1
                mask[:,28:36,28:36]=2
                return image,mask
            result_dir=root/"results"
            with patch.multiple(
                evaluate_test,
                ENSEMBLE_DIR=model_dir,
                RESULTS_DIR=result_dir,
                FOLDS_FILE=folds_file,
                DEVICE="cpu",
                BATCH_SIZE=2,
                LOG_EVERY_BATCHES=100,
                THRESHOLD_MODE="fixed",
            ):
                member=evaluate_test.load_member_spec("resnet50",1,test_ids)
                with patch("evaluate_test.read_ms_paths",return_value={}), \
                     patch("evaluate_test.read_index",return_value=fake_index), \
                     patch("evaluate_test.load_one_volume",side_effect=fake_volume):
                    evaluate_test.run_one_test([member],test_ids,"synthetic")
            with (result_dir/"synthetic_summary.csv").open(encoding="utf-8-sig") as f:
                summary=list(csv.DictReader(f))
            self.assertEqual(len(summary),1)
            self.assertEqual(int(summary[0]["n_test_patients"]),20)
            with (result_dir/"synthetic_patients.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))),20)

    def test_selection(self):
        from unittest.mock import patch
        self.assertEqual(len(evaluate_test.selected_pairs()),12)
        with self.assertRaises(ValueError):
            with patch.object(
                evaluate_test, "MODELS_TO_TEST",
                [("resnet50",2),("resnet50",2)],
            ):
                evaluate_test.selected_pairs()

    def test_existing_results_are_skipped_only_when_complete(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / "summary.csv", Path(d) / "patients.csv"]
            for path in paths:
                path.write_text("data", encoding="utf-8")
            with patch.object(evaluate_test, "OVERWRITE_RESULTS", False), \
                 patch.object(evaluate_test, "SKIP_EXISTING_RESULTS", True):
                self.assertFalse(evaluate_test.should_run_with_existing_outputs(paths))
                paths[1].unlink()
                with self.assertRaises(FileExistsError):
                    evaluate_test.should_run_with_existing_outputs(paths)

if __name__=="__main__":
    unittest.main(verbosity=2)
