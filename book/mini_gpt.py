"""第 01 篇：在 CPU 上训练一台小型 GPT。用法见 part-01.html。"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


def sentences(times):
    return [
        f"{time}下{weather}，出门记得带{item}。"
        for time in times
        for weather, item in [("雨", "雨伞"), ("雪", "手套")]
    ]


TRAIN = sentences(["今天", "明天", "今早"])
VALID = sentences(["明早"])
VOCAB = "".join(sorted(set("".join(TRAIN))))
CHECKPOINT = Path("mini_gpt.pt")


def encode(text):
    ids = []
    for char in text:
        if char not in VOCAB:
            raise ValueError(f"实验词表中没有 {char!r}，可用字符：{VOCAB}")
        ids.append(VOCAB.index(char))
    return ids


def decode(ids):
    return "".join(VOCAB[i] for i in ids)


def make_batch(lines):
    seq = torch.tensor([encode(line) for line in lines], dtype=torch.long)
    return seq[:, :-1], seq[:, 1:]


@dataclass(frozen=True)
class Config:
    vocab_size: int = len(VOCAB)
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.n_embd % cfg.n_head:
            raise ValueError("n_embd 必须能被 n_head 整除")
        self.heads = cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        mask = torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool).tril()
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x, past=None):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, C // self.heads).transpose(1, 2)
        k = k.view(B, T, self.heads, C // self.heads).transpose(1, 2)
        v = v.view(B, T, self.heads, C // self.heads).transpose(1, 2)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)

        # 新 Query 从历史长度 P 开始编号；一次也可追加多个 Token。
        P = k.size(2) - T
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        visible = self.mask[P:P + T, :P + T]
        weights = scores.masked_fill(~visible, -torch.inf).softmax(dim=-1)
        y = self.attn_drop(weights) @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(y)), (k, v)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C = cfg.n_embd
        self.ln_1 = nn.LayerNorm(C)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(C)
        self.mlp = nn.Sequential(
            nn.Linear(C, 4 * C), nn.GELU(approximate="tanh"),
            nn.Linear(4 * C, C), nn.Dropout(cfg.dropout),
        )

    def forward(self, x, past=None):
        update, kv = self.attn(self.ln_1(x), past)
        x = x + update
        x = x + self.mlp(self.ln_2(x))
        return x, kv


class GPT(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

        residuals = {block.attn.c_proj.weight for block in self.blocks}
        residuals.update(block.mlp[2].weight for block in self.blocks)
        for name, param in self.named_parameters():
            if param.ndim == 2:
                std = 0.02 / math.sqrt(2 * cfg.n_layer) if param in residuals else 0.02
                nn.init.normal_(param, std=std)
            elif name.endswith("bias"):
                nn.init.zeros_(param)

    def forward(self, idx, past_kv=None, use_cache=False):
        if idx.ndim != 2 or idx.numel() == 0:
            raise ValueError("输入应为非空的 [B, T] 编号矩阵")
        if past_kv is not None and len(past_kv) != len(self.blocks):
            raise ValueError("每一层都需要一对 K、V")
        P = 0 if past_kv is None else past_kv[0][0].size(2)
        T = idx.size(1)
        if P + T > self.cfg.block_size:
            raise ValueError(f"输入与缓存总长 {P + T} 超过位置表长度 {self.cfg.block_size}")
        pos = torch.arange(P, P + T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        cache = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            past = None if past_kv is None else past_kv[i]
            x, kv = block(x, past)
            if cache is not None:
                cache.append(kv)
        return self.lm_head(self.ln_f(x)), cache


def token_losses(model, batch):
    x, y = batch
    logits, _ = model(x)
    return F.cross_entropy(logits.transpose(1, 2), y, reduction="none")


@torch.no_grad()
def report(model, step, train_batch, valid_batch):
    model.eval()
    train = token_losses(model, train_batch)
    valid = token_losses(model, valid_batch)
    print(f"step={step:2d}  train={train.mean():.4f}  val={valid.mean():.4f}"
          f"  val[带]={valid[:, 9].mean():.4f}")


def learning_rate(step, total, warmup=4, peak=0.003):
    if step <= warmup:
        return peak * step / warmup
    ratio = (step - warmup) / (total - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * ratio)))


def make_optimizer(model):
    return torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.1},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ], betas=(0.9, 0.95))


def train(model, steps=80):
    train_batch, valid_batch = make_batch(TRAIN), make_batch(VALID)
    optimizer = make_optimizer(model)
    report(model, 0, train_batch, valid_batch)
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = token_losses(model, train_batch).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, steps)
        optimizer.step()
        if step % 20 == 0 or step == steps:
            report(model, step, train_batch, valid_batch)


def load_model():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError("请先在当前目录运行 python mini_gpt.py train")
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if saved["vocab"] != VOCAB:
        raise ValueError("词表已变更，请重新训练")
    model = GPT()
    model.load_state_dict(saved["model"])
    return model.eval()


def next_token(logits, temperature, top_k, top_p):
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须是非负有限数")
    if not 1 <= top_k <= logits.size(-1) or not 0 < top_p <= 1:
        raise ValueError("top_k 应在 1 到词表大小之间，top_p 应在 (0, 1] 内")
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    scores, ids = logits.topk(top_k, dim=-1)
    weights = ((scores - scores[:, :1]) / temperature).softmax(dim=-1)
    if top_p < 1:
        # 看每项之前的累计概率，保留首次达到阈值的那一项。
        before = F.pad(weights[:, :-1].cumsum(dim=-1), (1, 0))
        weights = weights.masked_fill(before >= top_p, 0)
    return ids.gather(-1, torch.multinomial(weights, 1))


@torch.no_grad()
def generate(model, prompt, count=3, temperature=0.0, top_k=len(VOCAB), top_p=1.0):
    if not prompt or count < 1:
        raise ValueError("请提供非空前缀和正数生成长度")
    model.eval()
    idx = torch.tensor([encode(prompt)])
    cache = None
    result = []
    for _ in range(count):
        logits, cache = model(idx, past_kv=cache, use_cache=True)
        idx = next_token(logits[:, -1], temperature, top_k, top_p)
        result.append(idx.item())
    return prompt + decode(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="训练并保存推理权重 mini_gpt.pt")
    gen = commands.add_parser("generate", help="载入权重并续写")
    gen.add_argument("prompt")
    gen.add_argument("--count", type=int, default=3)
    gen.add_argument("--temperature", type=float, default=0.0)
    gen.add_argument("--top-k", type=int, default=len(VOCAB))
    gen.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if args.command == "train":
        model = GPT()
        train(model)
        torch.save({"model": model.state_dict(), "vocab": VOCAB}, CHECKPOINT)
        print(f"已保存推理权重：{CHECKPOINT}")
    else:
        try:
            model = load_model()
            print(generate(model, args.prompt, args.count, args.temperature, args.top_k, args.top_p))
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
