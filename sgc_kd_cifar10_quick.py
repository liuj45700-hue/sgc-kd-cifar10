#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick Validation: SGC-KD vs Baselines on CIFAR-10
-------------------------------------------------
This variant sets smaller/faster teachers by default for quick validation:

- Teacher A = ResNet-32 (logit teacher), **60 epochs**
- Teacher B = VGGSmall(width=32) (feature teacher), **60 epochs**
- Student  = ResNet-20, default **160 epochs**

Supported modes:
  - 'ce'         : Student-only Cross Entropy
  - 'kd'         : Hinton KD (logit distillation)
  - 'fitnet'     : Feature-based KD (FitNet-style)
  - 'ca_mkd'     : Confidence-Aware Multi-Teacher KD (label-guided)
  - 'aekd_lite'  : Agreement-based weighting (simplified AEKD idea)
  - 'sgc_kd'     : Student-Guided Complementary KD (your idea)
  - 'rl_gate'    : Gated weighting via a tiny MLP (proxy of RL)

Usage:
------
# 1) Train teachers (quick: 60 epochs)
python sgc_kd_cifar10_quick.py --train_teachers --teacher_epochs 60 --device cuda

# 2) Train student (160 epochs by default)
python sgc_kd_cifar10_quick.py --mode sgc_kd --epochs 160 --T 4.0 --lambdaA 1.0 --lambdaB 5.0 --ema 0.9 --device cuda

Files:
  - checkpoints/teacherA.pth, checkpoints/teacherB.pth
  - checkpoints/student_<mode>.pth
  - logs/<mode>_metrics.csv
"""
import os, csv, argparse
from dataclasses import dataclass
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision, torchvision.transforms as T
import numpy as np

def seed_everything(seed=42):
    import random, numpy as np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def accuracy(output, target, topk=(1,)):
    maxk = max(topk); bs = target.size(0)
    _, pred = output.topk(maxk, 1, True, True); pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / bs))
    return res

class EMA:
    def __init__(self, beta=0.9): self.beta, self.state = beta, None
    def update(self, x: torch.Tensor):
        v = x.detach()
        if self.state is None: self.state = v.clone()
        else: self.state.mul_(self.beta).add_(v, alpha=1 - self.beta)
        return self.state

class MovingAverage:
    def __init__(self, beta=0.98, eps=1e-8): self.beta, self.eps, self.m = beta, eps, None
    def update(self, x: torch.Tensor):
        val = x.detach().mean()
        self.m = val if self.m is None else self.beta*self.m + (1-self.beta)*val
        return self.m + self.eps

def cosine_sim(a, b, dim=1, eps=1e-8):
    a = F.normalize(a, dim=dim, eps=eps); b = F.normalize(b, dim=dim, eps=eps)
    return (a*b).sum(dim=dim)

# ---- models ----

class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes)
            )
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out); return out

class ResNet_CIFAR(nn.Module):
    def __init__(self, depth=20, num_classes=10, base=16):
        super().__init__()
        assert (depth - 2) % 6 == 0
        n = (depth - 2) // 6
        self.in_planes = base
        self.conv1 = nn.Conv2d(3, base, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(base)
        self.layer1 = self._make_layer(base, n, 1)
        self.layer2 = self._make_layer(base*2, n, 2)
        self.layer3 = self._make_layer(base*4, n, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(base*4, num_classes)
    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1); layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s)); self.in_planes = planes
        return nn.Sequential(*layers)
    def forward(self, x, return_features=False, feat_level=2):
        x = F.relu(self.bn1(self.conv1(x)))
        f1 = self.layer1(x); f2 = self.layer2(f1); f3 = self.layer3(f2)
        out = self.avgpool(f3).flatten(1); logits = self.fc(out)
        if return_features:
            feat = f1 if feat_level==1 else (f2 if feat_level==2 else f3)
            return logits, feat
        return logits

class VGGSmall(nn.Module):
    def __init__(self, num_classes=10, width=32):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(3, w, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(w, w, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(w, 2*w, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(2*w, 2*w, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(2*w, 4*w, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(4*w, 4*w, 3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2),
        )
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(4*w, num_classes)
    def forward(self, x, return_features=False, feat_level=None):
        f = self.features(x); out = self.avg(f).flatten(1); logits = self.classifier(out)
        return (logits, f) if return_features else logits

# ---- losses ----

def ce_loss(logits, target): return F.cross_entropy(logits, target)
def kd_kl_loss(s_logits, t_logits, T=4.0):
    p_s = F.log_softmax(s_logits/T, dim=1); p_t = F.softmax(t_logits/T, dim=1)
    return F.kl_div(p_s, p_t, reduction='batchmean') * (T*T)
def mse_loss(a, b): return F.mse_loss(a, b)

# ---- data ----

def get_cifar10(root='./data', batch_size=128, num_workers=4, aug=True):
    normalize = T.Normalize((0.4914, 0.4822, 0.4465),(0.247, 0.243, 0.261))
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), normalize]) if aug else T.Compose([T.ToTensor(), normalize])
    test_tf = T.Compose([T.ToTensor(), normalize])
    trainset = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=train_tf)
    testset  = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=test_tf)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, persistent_workers=True)
    testloader  = DataLoader(testset,  batch_size=256, shuffle=False, num_workers=num_workers, pin_memory=True, persistent_workers=True)
    return trainloader, testloader

# ---- train/eval helpers ----

def evaluate(model, loader, device='cuda'):
    model.eval(); total, top1, loss_sum = 0, 0.0, 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x); loss = ce_loss(logits, y)
            acc1 = accuracy(logits, y, topk=(1,))[0].item(); bs = y.size(0)
            total += bs; top1 += acc1*bs/100.0; loss_sum += loss.item()*bs
    return loss_sum/total, (top1/total)*100.0

def train_one_epoch(model, loader, optimizer, device='cuda', scheduler=None):
    model.train(); loss_sum, total, top1 = 0.0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True); logits = model(x); loss = ce_loss(logits, y)
        loss.backward(); optimizer.step()
        if scheduler: scheduler.step()
        bs = y.size(0); loss_sum += loss.item()*bs; total += bs; top1 += accuracy(logits, y, (1,))[0].item()*bs/100.0
    return loss_sum/total, (top1/total)*100.0

# ---- teachers ----

def get_teacherA(num_classes=10): return ResNet_CIFAR(depth=32, num_classes=num_classes, base=16)
def get_teacherB(num_classes=10): return VGGSmall(num_classes=num_classes, width=32)
def get_student(num_classes=10):  return ResNet_CIFAR(depth=20, num_classes=num_classes, base=16)

def save_ckpt(model, path): os.makedirs(os.path.dirname(path), exist_ok=True); torch.save(model.state_dict(), path)
def load_ckpt(model, path, map_location='cpu'): model.load_state_dict(torch.load(path, map_location=map_location)); return model

def train_teacher(model, trainloader, testloader, device='cuda', epochs=60, lr=0.1, wd=5e-4):
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    total_steps = epochs * len(trainloader)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    best = 0.0
    for ep in range(1, epochs+1):
        train_one_epoch(model, trainloader, opt, device, sch)
        _, acc_te = evaluate(model, testloader, device); best = max(best, acc_te)
    return model, best

# ---- adapters & gates ----

class ConvAdapter(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__(); self.conv = nn.Conv2d(in_ch, out_ch, 1, bias=False); self.bn = nn.BatchNorm2d(out_ch)
    def forward(self, x): return self.bn(self.conv(x))

class GateMLP(nn.Module):
    def __init__(self, in_dim, hidden=64, num_teachers=2):
        super().__init__(); self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(True), nn.Linear(hidden, num_teachers))
    def forward(self, feat): return self.mlp(feat)

# ---- main student training ----

@dataclass
class KDConfig:
    mode: str = 'sgc_kd'
    T: float = 4.0
    lambdaA: float = 1.0
    lambdaB: float = 2.0
    ema: float = 0.9
    warmup_epochs: int = 20
    gate_hidden: int = 64
    feat_level_student: int = 2
    magnitude_balance: bool = True

def train_student(trainloader, testloader, device, cfg: KDConfig,
                  teacherA_path='checkpoints/teacherA.pth', teacherB_path='checkpoints/teacherB.pth',
                  epochs=160, lr=0.1, wd=5e-4, save_path='checkpoints/student.pth', log_path='logs/metrics.csv'):
    os.makedirs('logs', exist_ok=True)
    student = get_student().to(device)
    teacherA = get_teacherA().to(device).eval(); teacherB = get_teacherB().to(device).eval()
    load_ckpt(teacherA, teacherA_path, device); load_ckpt(teacherB, teacherB_path, device)
    for p in teacherA.parameters(): p.requires_grad_(False)
    for p in teacherB.parameters(): p.requires_grad_(False)

    adapter, adapter_opt, sched_ad = None, None, None
    if cfg.mode in ['fitnet','sgc_kd']:
        with torch.no_grad():
            dummy = torch.zeros(1,3,32,32, device=device)
            _, s_feat = student(dummy, return_features=True, feat_level=cfg.feat_level_student)
            _, t_feat = teacherB(dummy, return_features=True)
        adapter = ConvAdapter(s_feat.size(1), t_feat.size(1)).to(device)
        adapter_opt = torch.optim.SGD(adapter.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)

    gate, gate_opt = None, None
    if cfg.mode == 'rl_gate':
        gate = GateMLP(in_dim=4, hidden=cfg.gate_hidden, num_teachers=2).to(device)
        gate_opt = torch.optim.Adam(gate.parameters(), lr=1e-3)

    opt = torch.optim.SGD(student.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    total_steps = epochs * len(trainloader)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    if adapter_opt: sched_ad = torch.optim.lr_scheduler.CosineAnnealingLR(adapter_opt, T_max=total_steps)

    ma_ce, ma_log, ma_feat = MovingAverage(), MovingAverage(), MovingAverage()

    fieldnames = ['epoch','train_loss','train_acc','test_loss','test_acc','wA_mean','wB_mean','T','lambdaA','lambdaB','mode']
    with open(log_path, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    best = 0.0
    for ep in range(1, epochs+1):
        student.train(); loss_sum, total, acc_sum = 0.0, 0, 0.0
        wA_collect, wB_collect = [], []

        for batch_idx, (x, y) in enumerate(trainloader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if adapter_opt: adapter_opt.zero_grad(set_to_none=True)
            if gate_opt: gate_opt.zero_grad(set_to_none=True)

            if cfg.mode in ['fitnet','sgc_kd']:
                s_logits, s_feat = student(x, return_features=True, feat_level=cfg.feat_level_student)
            else:
                s_logits = student(x); s_feat = None

            with torch.no_grad():
                tA_logits = teacherA(x)
                if cfg.mode in ['fitnet','sgc_kd','aekd_lite','rl_gate','ca_mkd']:
                    tB_logits, tB_feat = teacherB(x, return_features=True)
                else:
                    tB_logits = teacherB(x); tB_feat = None

            L_ce = ce_loss(s_logits, y)
            L_log = torch.zeros([], device=device); L_feat = torch.zeros([], device=device)
            wA = torch.ones([], device=device); wB = torch.ones([], device=device)

            if cfg.mode == 'ce':
                pass
            elif cfg.mode == 'kd':
                L_log = kd_kl_loss(s_logits, tA_logits, cfg.T)
            elif cfg.mode == 'fitnet':
                s_feat_aligned = adapter(s_feat); L_feat = mse_loss(s_feat_aligned, tB_feat.detach())
            elif cfg.mode == 'ca_mkd':
                with torch.no_grad():
                    CE_A = ce_loss(tA_logits, y); CE_B = ce_loss(tB_logits, y)
                    w = torch.softmax(-torch.stack([CE_A, CE_B]), dim=0); wA, wB = w[0], w[1]
                L_log = wA * kd_kl_loss(s_logits, tA_logits, cfg.T) + wB * kd_kl_loss(s_logits, tB_logits, cfg.T)
            elif cfg.mode == 'aekd_lite':
                with torch.no_grad():
                    entA = -(F.softmax(tA_logits,1)*F.log_softmax(tA_logits,1)).sum(1).mean()
                    entB = -(F.softmax(tB_logits,1)*F.log_softmax(tB_logits,1)).sum(1).mean()
                    agree = F.kl_div(F.log_softmax(tA_logits,1), F.softmax(tB_logits,1), reduction='batchmean') + \
                            F.kl_div(F.log_softmax(tB_logits,1), F.softmax(tA_logits,1), reduction='batchmean')
                    prefA = (entB / (entA + entB + 1e-8)); prefB = (entA / (entA + entB + 1e-8))
                    agree_w = torch.clamp(1.0 / (1.0 + agree), 0.0, 1.0)
                    wA = agree_w * 0.5 + (1 - agree_w) * prefA; wB = agree_w * 0.5 + (1 - agree_w) * prefB
                L_log = wA * kd_kl_loss(s_logits, tA_logits, cfg.T) + wB * kd_kl_loss(s_logits, tB_logits, cfg.T)
            elif cfg.mode == 'rl_gate':
                with torch.no_grad():
                    CE_s = ce_loss(s_logits, y).detach()
                    CE_A = ce_loss(tA_logits, y).detach()
                    CE_B = ce_loss(tB_logits, y).detach()
                    agree = (F.kl_div(F.log_softmax(tA_logits,1), F.softmax(tB_logits,1), reduction='batchmean') + \
                             F.kl_div(F.log_softmax(tB_logits,1), F.softmax(tA_logits,1), reduction='batchmean')).detach()
                gate_in = torch.tensor([CE_s.item(), CE_A.item(), CE_B.item(), agree.item()], device=device).unsqueeze(0)
                if gate is None:
                    gate = GateMLP(in_dim=4, hidden=cfg.gate_hidden, num_teachers=2).to(device)
                    gate_opt = torch.optim.Adam(gate.parameters(), lr=1e-3)
                w_logits = gate(gate_in); w_probs = F.softmax(w_logits, dim=1)[0]; wA, wB = w_probs[0], w_probs[1]
                L_log = wA * kd_kl_loss(s_logits, tA_logits, cfg.T) + wB * kd_kl_loss(s_logits, tB_logits, cfg.T)
            elif cfg.mode == 'sgc_kd':

                # ===== 初始化 GradNorm 状态 =====
                if not hasattr(train_student, "lambdaA_dyn"):
                    train_student.lambdaA_dyn = torch.tensor(1.0, device=device)
                    train_student.lambdaB_dyn = torch.tensor(1.0, device=device)
                    train_student.L_logit_init = None
                    train_student.L_feat_init = None

                lambdaA_base, lambdaB_base = 1.0, 5.0  # 静态缩放因子（防止 KL/MSE 数值差距）
                alpha = 0.5  # GradNorm 动态调整速率
                update_interval = 100  # 每100 batch更新一次

                # ===== Teacher A (logit KD) =====
                with torch.no_grad():
                    # 学生 CE loss 作为 Teacher A 的参考指标
                    scoreA = ce_loss(s_logits, y).detach().unsqueeze(0)
                    # 温度缩放 (tau)，避免过于极端
                    tau = 0.7
                    wA = torch.sigmoid(scoreA / tau)

                L_log = kd_kl_loss(s_logits, tA_logits, cfg.T)

                # ===== Teacher B (feature KD) =====
                s_feat_aligned = adapter(s_feat)
                if s_feat_aligned.shape[2:] != tB_feat.shape[2:]:
                    s_feat_aligned = F.adaptive_avg_pool2d(s_feat_aligned, tB_feat.shape[2:])

                with torch.no_grad():
                    scoreB = F.mse_loss(s_feat_aligned, tB_feat, reduction='mean').detach().unsqueeze(0)
                    tau = 0.7
                    wB = torch.sigmoid(scoreB / tau)

                L_feat = mse_loss(s_feat_aligned, tB_feat.detach())

                # ===== 归一化处理 (保证 wA+wB=1) =====
                sum_w = wA + wB + 1e-8
                wA = wA / sum_w
                wB = wB / sum_w

                # ===== 最小下限 (保证两位老师都有贡献) =====
                floor = 0.3
                wA = floor + (1 - 2 * floor) * wA
                wB = floor + (1 - 2 * floor) * wB
                # 再次归一化，避免总和偏差
                sum_w = wA + wB + 1e-8
                wA = wA / sum_w
                wB = wB / sum_w

                # ===== GradNorm 动态 λ 更新 =====
                if train_student.L_logit_init is None:
                    train_student.L_logit_init = L_log.detach().item()
                    train_student.L_feat_init = L_feat.detach().item()

                if batch_idx % update_interval == 0:
                    grads_A = torch.autograd.grad(L_log, student.parameters(),
                                                  retain_graph=True, allow_unused=True)
                    grads_B = torch.autograd.grad(L_feat, student.parameters(),
                                                  retain_graph=True, allow_unused=True)

                    G_A = torch.sqrt(sum((g.norm(2) ** 2 for g in grads_A if g is not None)) + 1e-8)
                    G_B = torch.sqrt(sum((g.norm(2) ** 2 for g in grads_B if g is not None)) + 1e-8)
                    avg_G = (G_A + G_B) / 2.0

                    # 目标下降率 (loss / 初始 loss)
                    r_A = (L_log.detach() / train_student.L_logit_init) / (
                            ((L_log.detach() / train_student.L_logit_init) +
                             (L_feat.detach() / train_student.L_feat_init)) / 2 + 1e-8)
                    r_B = (L_feat.detach() / train_student.L_feat_init) / (
                            ((L_log.detach() / train_student.L_logit_init) +
                             (L_feat.detach() / train_student.L_feat_init)) / 2 + 1e-8)

                    ratio_A = (G_A / (avg_G * r_A + 1e-8)) ** alpha
                    ratio_B = (G_B / (avg_G * r_B + 1e-8)) ** alpha
                    train_student.lambdaA_dyn = (train_student.lambdaA_dyn * ratio_A).detach()
                    train_student.lambdaB_dyn = (train_student.lambdaB_dyn * ratio_B).detach()

                    # 限制范围 [0.1, 10.0]
                    train_student.lambdaA_dyn = torch.clamp(train_student.lambdaA_dyn, 0.1, 10.0)
                    train_student.lambdaB_dyn = torch.clamp(train_student.lambdaB_dyn, 0.1, 10.0)

                    # if batch_idx % (update_interval * 2) == 0:
                    #     print(f"[GradNorm] λA={train_student.lambdaA_dyn.item():.3f}, "
                    #           f"λB={train_student.lambdaB_dyn.item():.3f}")

                # ===== 合成有效 λ =====
                cfg.lambdaA = lambdaA_base * train_student.lambdaA_dyn
                cfg.lambdaB = lambdaB_base * train_student.lambdaB_dyn

            else:
                raise ValueError(f"Unknown mode: {cfg.mode}")

            kd_scale = 0.0 if ep <= cfg.warmup_epochs else 1.0
            if cfg.magnitude_balance:
                m_ce = MovingAverage().update(L_ce)
                m_log = MovingAverage().update(L_log) if (L_log.detach().item()!=0) else torch.tensor(1.0, device=device)
                m_feat= MovingAverage().update(L_feat) if (L_feat.detach().item()!=0) else torch.tensor(1.0, device=device)
                loss = (L_ce / m_ce) + kd_scale * (cfg.lambdaA * wA * (L_log / m_log) + cfg.lambdaB * wB * (L_feat / m_feat))
            else:
                loss = L_ce + kd_scale * (cfg.lambdaA * wA * L_log + cfg.lambdaB * wB * L_feat)

            loss.backward(); opt.step(); sch.step()
            if adapter_opt: adapter_opt.step(); sched_ad.step()
            if gate_opt: gate_opt.step()

            bs = y.size(0); loss_sum += loss.item()*bs; total += bs
            acc_sum += accuracy(s_logits, y, (1,))[0].item()*bs/100.0
            wA_collect.append(float(wA.detach().cpu().item()) if torch.is_tensor(wA) else float(wA))
            wB_collect.append(float(wB.detach().cpu().item()) if torch.is_tensor(wB) else float(wB))

        train_loss = loss_sum/total; train_acc = (acc_sum/total)*100.0
        test_loss, test_acc = evaluate(student, testloader, device)
        if test_acc > best: best = test_acc; save_ckpt(student, save_path)

        with open(log_path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow({
                'epoch': ep, 'train_loss': f'{train_loss:.4f}', 'train_acc': f'{train_acc:.2f}',
                'test_loss': f'{test_loss:.4f}', 'test_acc': f'{test_acc:.2f}',
                'wA_mean': f'{(sum(wA_collect)/max(1,len(wA_collect))):.3f}', 'wB_mean': f'{(sum(wB_collect)/max(1,len(wB_collect))):.3f}',
                'T': cfg.T, 'lambdaA': cfg.lambdaA, 'lambdaB': cfg.lambdaB, 'mode': cfg.mode
            })
        print(f"[{cfg.mode}] Epoch {ep:03d}/{epochs} | Train {train_loss:.3f}/{train_acc:.2f}% | "
              f"Test {test_loss:.3f}/{test_acc:.2f}% | wA~{(sum(wA_collect)/max(1,len(wA_collect))):.2f} wB~{(sum(wB_collect)/max(1,len(wB_collect))):.2f}")

    print(f"Best test acc ({cfg.mode}): {best:.2f}% -> saved to {save_path}")
    return best

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--data', default='./data')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=160)           # student epochs
    parser.add_argument('--teacher_epochs', type=int, default=60)    # teacher epochs
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--wd', type=float, default=5e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_teachers', action='store_true')
    parser.add_argument('--mode', default='sgc_kd', choices=['ce','kd','fitnet','ca_mkd','aekd_lite','sgc_kd','rl_gate'])
    parser.add_argument('--T', type=float, default=4.0)
    parser.add_argument('--lambdaA', type=float, default=1.0)
    parser.add_argument('--lambdaB', type=float, default=5.0)
    parser.add_argument('--ema', type=float, default=0.9)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--gate_hidden', type=int, default=64)
    parser.add_argument('--feat_level_student', type=int, default=2)
    parser.add_argument('--no_mag_balance', action='store_true')
    args = parser.parse_args()

    seed_everything(args.seed)
    device = args.device
    trainloader, testloader = get_cifar10(root=args.data, batch_size=args.batch_size)
    os.makedirs('checkpoints', exist_ok=True)

    if args.train_teachers:
        print("==> Training Teacher A (ResNet-32, quick)")
        tA = get_teacherA().to(device)
        tA, bestA = train_teacher(tA, trainloader, testloader, device, epochs=args.teacher_epochs, lr=args.lr, wd=args.wd)
        save_ckpt(tA, 'checkpoints/teacherA.pth'); print(f"Teacher A best acc: {bestA:.2f}%")

        print("==> Training Teacher B (VGGSmall width=32, quick)")
        tB = get_teacherB().to(device)
        tB, bestB = train_teacher(tB, trainloader, testloader, device, epochs=args.teacher_epochs, lr=args.lr, wd=args.wd)
        save_ckpt(tB, 'checkpoints/teacherB.pth'); print(f"Teacher B best acc: {bestB:.2f}%")
        return

    cfg = KDConfig(mode=args.mode, T=args.T, lambdaA=args.lambdaA, lambdaB=args.lambdaB,
                   ema=args.ema, warmup_epochs=args.warmup, gate_hidden=args.gate_hidden,
                   feat_level_student=args.feat_level_student, magnitude_balance=not args.no_mag_balance)

    log_path = f"logs/{args.mode}_metrics.csv"; save_path = f"checkpoints/student_{args.mode}.pth"
    print("==> Training Student:", args.mode)
    print(f"Hyperparams: T={cfg.T}, lambdaA={cfg.lambdaA}, lambdaB={cfg.lambdaB}, warmup={cfg.warmup_epochs}, ema={cfg.ema}")
    train_student(trainloader, testloader, device, cfg,
                  teacherA_path='checkpoints/teacherA.pth', teacherB_path='checkpoints/teacherB.pth',
                  epochs=args.epochs, lr=args.lr, wd=args.wd, save_path=save_path, log_path=log_path)

if __name__ == '__main__':
    main()
