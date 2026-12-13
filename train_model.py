# -*- coding: utf-8 -*-
"""Обучает ОДНУ модель U-Net/U-Net++ на одном фолде.

Вызывается run_experiment.py. Прямой запуск:
python train_model.py --config experiments/experiment_001/experiment_config.json --encoder resnet50 --fold 1

Никаких resume/optimizer checkpoint: сохраняются только history.csv и best_model.pth.
"""
from __future__ import annotations
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import timm
from torch import nn
from torch.utils.data import DataLoader

from core.config import ENCODERS, digest_json, file_sha256, fold_lists, model_run_dir, read_json, write_json
from core.data import PatientBalancedSampler, RamVolumes, SliceDataset, read_index, read_ms_paths
from core.losses import compute_loss
from core.metrics import MetricsCollector
from core.models import create_model
from core.utils import atomic_save, gpu_memory, logger_for, seed_everything

HISTORY_FIELDS = [
    "epoch", "train_loss", "train_ce", "train_liver_dice_loss", "train_tumor_dice_loss",
    "liver_macro_dice", "liver_macro_precision", "liver_macro_recall",
    "tumor_macro_dice", "tumor_macro_precision", "tumor_macro_recall",
    "liver_micro_dice", "tumor_micro_dice", "n_tumor_patients",
    "fp_patients_without_tumor", "fp_no_tumor_slices_pct",
    "tumor_fp_pixels_per_no_liver_slice", "tumor_fp_pixels_per_liver_no_tumor_slice",
    "tumor_fp_pixels_per_tumor_gt_slice",
    "lr_encoder", "lr_decoder", "train_seconds", "val_seconds", "epoch_seconds",
    "gpu_peak_gib", "is_best",
]

@torch.inference_mode()
def validate(model, loader, patient_ids, device, log, amp_dtype):
    model.eval()
    collector = MetricsCollector(patient_ids)
    start = time.monotonic()
    for n,(x,y,pids) in enumerate(loader,1):
        x=x.to(device, non_blocking=True)
        y=y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype):
            pred=model(x).argmax(1)
        collector.update(pred,y,pids)
        if n % 250 == 0 or n == len(loader):
            log.info("  VAL: %s/%s batches",n,len(loader))
    metrics=collector.summary()
    metrics["val_seconds"]=time.monotonic()-start
    return metrics


def dry_gpu_check(model, cfg, device, log, amp_dtype):
    model.train()
    size=int(cfg["image_size"])
    bs=int(cfg["batch_size"])
    log.info("Пробный forward/backward: B=%d 3x%dx%d",bs,size,size)
    try:
        x=torch.zeros((bs,3,size,size),device=device)
        y=torch.zeros((bs,size,size),device=device,dtype=torch.long)
        y[:,size//4:3*size//4,size//4:3*size//4]=1
        y[:,size//2-16:size//2+16,size//2-16:size//2+16]=2
        cw=torch.tensor(cfg["ce_class_weights"], device=device,dtype=torch.float32)
        with torch.autocast("cuda", dtype=amp_dtype):
            logits=model(x)
            if tuple(logits.shape)!=(bs,3,size,size):
                raise RuntimeError(f"Некорректная форма выхода: {tuple(logits.shape)}")
            loss,_=compute_loss(logits,y,cw,cfg["loss_weights"])
        if not torch.isfinite(loss):
            raise ValueError("NaN/Inf на пробном батче")
        loss.backward()
        torch.cuda.synchronize()
        log.info("Проверка ОК: loss %.4f, %s",loss.item(),gpu_memory())
    finally:
        model.zero_grad(set_to_none=True)
        for name in ("x","y","cw","logits","loss"):
            if name in locals():
                del locals()[name]
        torch.cuda.empty_cache()


def train(config_path, encoder, fold):
    cfg=read_json(config_path)
    if encoder not in ENCODERS:
        raise ValueError(f"Неизвестный энкодер: {encoder}")
    exp_root=Path(config_path).resolve().parent
    architecture=cfg["architecture"]
    run_dir=model_run_dir(exp_root,architecture,encoder,fold)
    # Защита от случайной потери результатов: каталог создает управляющий скрипт,
    # но существующие результаты не переписываются даже при прямом запуске.
    if (run_dir/"history.csv").exists() or (run_dir/"best_model.pth").exists() or (run_dir/"completed.json").exists():
        raise FileExistsError(f"Обучение уже начиналось: {run_dir}. Нужен новый каталог.")
    log=logger_for(run_dir)
    started=time.monotonic()
    log.info("START %s %s fold_%d",architecture,encoder,fold)
    log.info("PyTorch=%s timm=%s CUDA=%s",torch.__version__,timm.__version__,torch.version.cuda)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Нужна CUDA с поддержкой BF16 (RTX 4070 поддерживает)")
    device=torch.device("cuda")
    dtype=torch.bfloat16
    torch.backends.cudnn.benchmark=True
    effective_seed=int(cfg["seed"])+fold  # одинаковый fold seed для всех 5 энкодеров
    seed_everything(effective_seed)
    folds_path=Path(cfg["folds_file"])
    train_ids,val_ids,test_ids,split_hash=fold_lists(folds_path,fold)
    fold_file_hash=file_sha256(folds_path)
    log.info("Train=%d Val=%d Test-заблокирован=%d | fold digest=%s",
             len(train_ids),len(val_ids),len(test_ids),split_hash)
    log.info("Test ID проверены; тестовые тома при обучении не загружаются")
    model_cfg={**cfg,"encoder":encoder,"encoder_timm_name":ENCODERS[encoder],"fold":fold,
               "fold_sha256":fold_file_hash,"split_hash":split_hash,
               "seed_actual":effective_seed,"run_dir":str(run_dir),
               "created_at":datetime.now().isoformat(timespec="seconds")}
    write_json(run_dir/"config.json",model_cfg)
    log.info("Создание модели с ImageNet-весами: %s",ENCODERS[encoder])
    model=create_model(architecture,encoder,pretrained=bool(cfg["pretrained"])).to(device)
    log.info("Всего параметров %.2f M; энкодер %.2f M, признаки %s",
             sum(p.numel() for p in model.parameters())/1e6,
             sum(p.numel() for p in model.encoder.parameters())/1e6,
             model.feature_channels)
    dry_gpu_check(model,cfg,device,log,dtype)
    data_paths=read_ms_paths(Path(cfg["data_dir"]))
    index=read_index(Path(cfg["index_dir"]),train_ids+val_ids)
    ram=RamVolumes()
    ram.load(train_ids,data_paths,index,int(cfg["image_size"]),cfg["hu_window"],log,"TRAIN")
    ram.load(val_ids,data_paths,index,int(cfg["image_size"]),cfg["hu_window"],log,"VAL")
    tr=SliceDataset(train_ids,index,ram,augment=True,context_slices=int(cfg["context_slices"]))
    va=SliceDataset(val_ids,index,ram,augment=False,context_slices=int(cfg["context_slices"]))
    sampler=PatientBalancedSampler(tr,cfg["sampling_proportions"],int(cfg["samples_per_epoch"]),effective_seed)
    train_loader=DataLoader(tr,batch_size=int(cfg["batch_size"]),sampler=sampler,num_workers=0,pin_memory=True)
    val_loader=DataLoader(va,batch_size=int(cfg["val_batch_size"]),shuffle=False,num_workers=0,pin_memory=True)
    params_encoder=list(model.encoder.parameters())
    params_decoder=[p for n,p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer=torch.optim.AdamW([
        {"params":params_encoder,"lr":float(cfg["lr_encoder"])},
        {"params":params_decoder,"lr":float(cfg["lr_decoder"])},
    ],weight_decay=float(cfg["weight_decay"]))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,mode="max",factor=.5,patience=int(cfg["scheduler_patience"]),min_lr=1e-7)
    ce_weights=torch.tensor(cfg["ce_class_weights"],device=device,dtype=torch.float32)
    hist=run_dir/"history.csv"
    with hist.open("w",encoding="utf-8-sig",newline="") as f:
        csv.DictWriter(f,fieldnames=HISTORY_FIELDS).writeheader()
    best=-1.0
    best_epoch=0
    unimproved=0
    for epoch in range(1,int(cfg["max_epochs"])+1):
        epoch_start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        model.train()
        sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        totals=[0.,0.,0.,0.]
        n_batches=len(train_loader)
        steps_accum=int(cfg["accumulation_steps"])
        log.info("EPOCH %d/%d | batches=%d | learning rates %.2g/%.2g",epoch,cfg["max_epochs"],n_batches,
                 optimizer.param_groups[0]["lr"],optimizer.param_groups[1]["lr"])
        train_start=time.monotonic()
        for bi,(x,y,_) in enumerate(train_loader,1):
            x=x.to(device,non_blocking=True)
            y=y.to(device,non_blocking=True)
            with torch.autocast("cuda",dtype=dtype):
                out=model(x)
                loss,(ce,dl,dt)=compute_loss(out,y,ce_weights,cfg["loss_weights"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN/Inf loss, эпоха {epoch}, batch {bi}")
            remaining=n_batches-((bi-1)//steps_accum)*steps_accum
            divisor=min(steps_accum,remaining)
            (loss/divisor).backward()
            if bi%steps_accum==0 or bi==n_batches:
                nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for j,v in enumerate((loss,ce,dl,dt)):
                totals[j]+=v.item()
            if bi%int(cfg["log_every_batches"])==0 or bi==n_batches:
                elapsed=time.monotonic()-train_start
                log.info("  TRAIN %d/%d | loss=%.4f CE=%.4f DL=%.4f DT=%.4f | %.1f min | %s",
                         bi,n_batches,*(s/bi for s in totals),elapsed/60,gpu_memory())
        train_seconds=time.monotonic()-train_start
        metrics=validate(model,val_loader,val_ids,device,log,dtype)
        score=metrics["tumor_macro_dice"]
        improved=score > best+float(cfg["min_dice_improvement"])
        scheduler.step(score)
        if improved:
            best,best_epoch,unimproved=score,epoch,0
        else:
            unimproved+=1
        log.info("VAL liver=%.4f tumor=%.4f P=%.4f R=%.4f; FP no-tumor slices=%.2f%%; best=%.4f@%d",
                 metrics["liver_macro_dice"],score,metrics["tumor_macro_precision"],
                 metrics["tumor_macro_recall"],metrics["fp_no_tumor_slices_pct"],best,best_epoch)
        line={"epoch":epoch,"train_loss":totals[0]/n_batches,"train_ce":totals[1]/n_batches,
              "train_liver_dice_loss":totals[2]/n_batches,"train_tumor_dice_loss":totals[3]/n_batches,
              **metrics,"lr_encoder":optimizer.param_groups[0]["lr"],
              "lr_decoder":optimizer.param_groups[1]["lr"],"train_seconds":train_seconds,
              "epoch_seconds":time.monotonic()-epoch_start,
              "gpu_peak_gib":torch.cuda.max_memory_allocated()/2**30,"is_best":int(improved)}
        with hist.open("a",encoding="utf-8-sig",newline="") as f:
            csv.DictWriter(f,fieldnames=HISTORY_FIELDS,extrasaction="ignore").writerow(line)
        if improved:
            atomic_save({"model":model.state_dict(),"epoch":epoch,"val_metrics":metrics,
                         "encoder":encoder,"encoder_timm_name":ENCODERS[encoder],
                         "architecture":architecture,"fold":fold,"split_hash":split_hash,
                         "fold_sha256":fold_file_hash,"config":model_cfg},run_dir/"best_model.pth")
            log.info("Сохранён новый best_model.pth (только веса + метаданные)")
        if unimproved>=int(cfg["early_stop_patience"]):
            log.info("EARLY STOP после %d эпох без улучшения",unimproved)
            break
    if not (run_dir/"best_model.pth").exists():
        raise RuntimeError("best_model.pth не создан")
    write_json(run_dir/"completed.json",{"status":"complete","encoder":encoder,"fold":fold,
                                          "best_epoch":best_epoch,"best_tumor_macro_dice":best,
                                          "epochs_run":epoch,"n_val_tumor_patients":int(metrics["n_tumor_patients"]),
                                          "seconds":time.monotonic()-started,
                                          "fold_sha256":fold_file_hash})
    log.info("COMPLETE: %s fold %d, best Dice=%.4f",encoder,fold,best)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--encoder",required=True,choices=sorted(ENCODERS))
    p.add_argument("--fold",type=int,required=True,choices=(1,2,3))
    args=p.parse_args()
    train(args.config,args.encoder,args.fold)

if __name__=="__main__":
    main()
