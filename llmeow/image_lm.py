"""
ImageLM: a text LLM with an image vocabulary added, so it can generate images
as sequences of VQ tokens.

    sequence = [left-padded prompt] [IMG_START] [256 image tokens]

    lm = ImageLM("Qwen/Qwen2.5-0.5B", prompts, "a photo")     # fresh, for training
    loss = lm.loss(codes, labels, cfg_dropout=0.1)
    loss = lm.loss_texts(codes, *lm.encode_texts(texts, length=48))   # free-text prompts
    codes = lm.generate([0, 1, 2])

    lm = ImageLM.load("runs/qwen05b_v2")                       # trained, for inference

2D RoPE (rope_2d=True)
----------------------
Every position becomes 3 numbers (t, h, w) and the rotary frequencies are split
between them (interleaved: frequency j follows component j % 3), like Qwen2-VL's
multimodal RoPE.
  - text tokens:  t = h = w = normal 1D position  ->  exactly the original RoPE,
                  so the pretrained language ability is untouched
  - image token at (row, col), image starting after position p:
                  t = p + 1, h = p + 1 + row, w = p + 1 + col
So attention between two image tokens "sees" their vertical and horizontal
distance directly, instead of a flat 1D distance (a pixel 16 tokens back is
the one right above).
"""

import contextlib
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


class MultiAxisRoPE(nn.Module):
    """Drop-in replacement for the model's rotary embedding that also accepts
    (3, B, T) position ids. (B, T) position ids give the original behaviour."""

    def __init__(self, orig):
        super().__init__()
        self.orig = orig
        n = orig.inv_freq.shape[0]
        axis = torch.arange(n) % 3                                   # 0 = t, 1 = h, 2 = w
        self.register_buffer("axis_onehot", F.one_hot(axis, 3).T.float()[:, None, None, :],
                             persistent=False)                       # (3, 1, 1, n)

    @torch.no_grad()
    def forward(self, x, position_ids):
        if position_ids.dim() == 2:
            return self.orig(x, position_ids)
        inv = self.orig.inv_freq.float().to(x.device)                # (n,)
        freqs = position_ids.float()[..., None] * inv                # (3, B, T, n)
        freqs = (freqs * self.axis_onehot.to(x.device)).sum(0)       # pick one axis per frequency
        emb = torch.cat((freqs, freqs), dim=-1)
        scale = getattr(self.orig, "attention_scaling", 1.0)
        return (emb.cos() * scale).to(x.dtype), (emb.sin() * scale).to(x.dtype)


class ImageLM:
    def __init__(self, llm_id, prompts, uncond_prompt, codebook=16384, grid=16,
                 device="cuda", grad_checkpointing=False, pretrained=True, rope_2d=False):
        self.llm_id, self.prompts, self.uncond_prompt = llm_id, list(prompts), uncond_prompt
        self.codebook, self.grid, self.n_img = codebook, grid, grid * grid
        self.device, self.rope_2d = device, rope_2d
        # bf16 autocast on CUDA; plain fp32 elsewhere (Mac / CPU)
        self.autocast = ((lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda"
                         else contextlib.nullcontext)

        self.tokenizer = AutoTokenizer.from_pretrained(llm_id)
        kw = dict(torch_dtype=torch.float32, attn_implementation="sdpa")
        if pretrained:
            self.model = AutoModelForCausalLM.from_pretrained(llm_id, **kw)
        else:  # architecture only; weights come from a saved state dict
            self.model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(llm_id), **kw)
        if rope_2d:
            self.model.model.rotary_emb = MultiAxisRoPE(self.model.model.rotary_emb)
        self.model.to(device)

        # Image token k  ->  id CODE_START + k ;  IMG_START right after them
        self.code_start = len(self.tokenizer)
        self.img_start_id = self.code_start + codebook
        old_rows = self.model.get_input_embeddings().weight.shape[0]
        self.model.resize_token_embeddings(self.img_start_id + 1, pad_to_multiple_of=64, mean_resizing=False)
        if pretrained:
            with torch.no_grad():  # new rows start near the average existing embedding
                emb = self.model.get_input_embeddings().weight
                mean, std = emb[:old_rows].mean(0), emb[:old_rows].std(0)
                new = emb[self.code_start:self.img_start_id + 1]
                new.copy_(mean + torch.randn_like(new) * std * 0.1)

        if grad_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.config.use_cache = False

        # Transformer body used by loss(). compile_for_training() swaps in a compiled
        # version; generate() always uses the plain one (its KV cache grows every
        # step, which would make a compiled model recompile over and over).
        self.train_body = self.model.model

        # Row / column of each of the 256 image tokens (raster order)
        idx = torch.arange(self.n_img, device=device)
        self.img_row, self.img_col = idx // grid, idx % grid

        # Prompt table: one row per label, plus the unconditional prompt for CFG
        texts = self.prompts + [uncond_prompt]
        self.uncond_idx = len(self.prompts)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        enc = [self.tokenizer.encode(t, add_special_tokens=False) for t in texts]
        self.p_len = max(len(e) for e in enc)
        self.prompt_ids = torch.tensor([[pad_id] * (self.p_len - len(e)) + e for e in enc], device=device)
        self.prompt_mask = torch.tensor([[0] * (self.p_len - len(e)) + [1] * len(e) for e in enc], device=device)

    def compile_for_training(self):
        """torch.compile the transformer body for training: fuses small operations
        (norms, activations, RoPE, residual adds) into fewer GPU kernels.
        Shares weights with self.model; the first steps are slow while it compiles."""
        self.train_body = torch.compile(self.model.model)

    # ------------------------------------------------------------------ info
    @property
    def tied_embeddings(self):
        return (self.model.get_output_embeddings().weight.data_ptr()
                == self.model.get_input_embeddings().weight.data_ptr())

    def num_params(self):
        return sum(p.numel() for p in self.model.parameters())

    def meta(self):
        """What ImageLM.load() needs to rebuild this model."""
        return {"llm_id": self.llm_id, "prompts": self.prompts, "uncond_prompt": self.uncond_prompt,
                "codebook": self.codebook, "grid": self.grid, "rope_2d": self.rope_2d}

    # ------------------------------------------------------------------ positions
    def image_positions(self, start, k0, k1):
        """Positions of image tokens k0..k1-1 for sequences whose IMG_START sits at `start` (B,).
        1D: start+1+k.  2D: (3, B, k1-k0) with t, h, w as described at the top."""
        k = torch.arange(k0, k1, device=self.device)
        base = start[:, None] + 1
        if not self.rope_2d:
            return base + k[None]
        t = base.expand(-1, len(k))
        h = base + self.img_row[k0:k1][None]
        w = base + self.img_col[k0:k1][None]
        return torch.stack([t, h, w])

    def prefix_positions(self, mask):
        """Prompt + IMG_START: ordinary positions; padding does not shift them."""
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        return pos.unsqueeze(0).expand(3, -1, -1) if self.rope_2d else pos

    # ------------------------------------------------------------------ core
    def encode_texts(self, texts, length=None):
        """Any prompt texts -> left-padded (ids, mask). Used for free-text prompts
        (prompts never seen in training, other languages, ...). With `length`, every
        prompt is cut / padded to exactly that many tokens (fixed shapes for torch.compile)."""
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        enc = [self.tokenizer.encode(t, add_special_tokens=False) for t in texts]
        if length is not None:
            enc = [e[:length] for e in enc]
        n = length or max(len(e) for e in enc)
        ids = torch.tensor([[pad_id] * (n - len(e)) + e for e in enc], device=self.device)
        mask = torch.tensor([[0] * (n - len(e)) + [1] * len(e) for e in enc], device=self.device)
        return ids, mask

    def build_inputs(self, labels, codes=None, prompt_ids=None, prompt_mask=None):
        """labels index the training prompts; or pass prompt_ids / prompt_mask directly."""
        if prompt_ids is None:
            prompt_ids, prompt_mask = self.prompt_ids[labels], self.prompt_mask[labels]
        B = prompt_ids.shape[0]
        ids = torch.cat([prompt_ids, torch.full((B, 1), self.img_start_id, device=self.device)], 1)
        mask = torch.cat([prompt_mask, torch.ones(B, 1, device=self.device, dtype=torch.long)], 1)
        pos = self.prefix_positions(mask)
        if codes is not None:
            start = pos[..., -1] if not self.rope_2d else pos[0, :, -1]
            ids = torch.cat([ids, codes + self.code_start], 1)
            mask = torch.cat([mask, torch.ones_like(codes)], 1)
            pos = torch.cat([pos, self.image_positions(start, 0, codes.shape[1])], -1)
        return ids, mask, pos

    def image_logits(self, h):
        """Score only the image tokens, not the whole text vocabulary."""
        W = self.model.get_output_embeddings().weight[self.code_start:self.code_start + self.codebook]
        return h @ W.T

    def loss(self, codes, labels, cfg_dropout=0.0):
        labels = labels.clone()
        if cfg_dropout > 0:  # sometimes hide the label so the model also learns "any image"
            labels[torch.rand(len(labels), device=self.device) < cfg_dropout] = self.uncond_idx
        ids, mask, pos = self.build_inputs(labels, codes)
        with self.autocast():
            h = self.train_body(input_ids=ids[:, :-1], attention_mask=mask[:, :-1],
                                position_ids=pos[..., :-1]).last_hidden_state
            logits = self.image_logits(h[:, self.p_len:])   # position of IMG_START predicts token 0
        return F.cross_entropy(logits.float().reshape(-1, self.codebook), codes.reshape(-1))

    def loss_texts(self, codes, prompt_ids, prompt_mask, per_sequence=False):
        """Loss of images `codes` under arbitrary prompts (from encode_texts).
        per_sequence=True -> (B,) mean loss of each sequence instead of one number."""
        ids, mask, pos = self.build_inputs(None, codes, prompt_ids=prompt_ids, prompt_mask=prompt_mask)
        with self.autocast():
            h = self.train_body(input_ids=ids[:, :-1], attention_mask=mask[:, :-1],
                                position_ids=pos[..., :-1]).last_hidden_state
            logits = self.image_logits(h[:, prompt_ids.shape[1]:])
        ce = F.cross_entropy(logits.float().reshape(-1, self.codebook), codes.reshape(-1),
                             reduction="none" if per_sequence else "mean")
        return ce.view(codes.shape).mean(1) if per_sequence else ce

    # ------------------------------------------------------------------ image -> text, plain text
    #   understanding sequence = [IMG_START] [256 image tokens] [question] [answer] [EOS] [pad]
    # IMG_START sits at position 0, the image tokens use the same (2D) positions as in
    # generation, and the text continues right after the largest image position.

    def text_logits(self, h):
        """Scores over the text vocabulary only (image tokens are never written as text)."""
        W = self.model.get_output_embeddings().weight[:self.code_start]
        return h @ W.T

    def encode_qa(self, questions, answers, length):
        """Right-padded question+answer(+EOS) -> ids, attention mask, loss mask (answer only)."""
        tok, eos = self.tokenizer, self.tokenizer.eos_token_id
        rows, att, lm = [], [], []
        for q, a in zip(questions, answers):
            qi = tok.encode(q, add_special_tokens=False)
            ai = tok.encode(a, add_special_tokens=False) + [eos] if a is not None else []
            seq = (qi + ai)[:length]
            n_q = min(len(qi), length)
            pad = length - len(seq)
            rows.append(seq + [eos] * pad)
            att.append([1] * len(seq) + [0] * pad)
            lm.append([0] * n_q + [1] * (len(seq) - n_q) + [0] * pad)
        t = lambda x: torch.tensor(x, device=self.device)
        return t(rows), t(att), t(lm)

    def build_i2t(self, codes, text_ids, text_mask):
        B, L = text_ids.shape
        dev = self.device
        ids = torch.cat([torch.full((B, 1), self.img_start_id, device=dev), codes + self.code_start, text_ids], 1)
        mask = torch.cat([torch.ones(B, 1 + self.n_img, device=dev, dtype=torch.long), text_mask], 1)
        if self.rope_2d:
            zero = torch.zeros(B, 1, device=dev, dtype=torch.long)
            img = self.image_positions(zero[:, 0], 0, self.n_img)          # (3, B, 256), starts at 1
            txt = (self.grid + 1 + torch.arange(L, device=dev))[None, None].expand(3, B, L)
            pos = torch.cat([zero[None].expand(3, B, 1), img, txt], -1)
        else:
            pos = torch.arange(1 + self.n_img + L, device=dev)[None].expand(B, -1)
        return ids, mask, pos

    def i2t_loss(self, codes, text_ids, text_mask, loss_mask):
        """Loss of the answer text given the image (and the question)."""
        ids, mask, pos = self.build_i2t(codes, text_ids, text_mask)
        with self.autocast():
            h = self.train_body(input_ids=ids[:, :-1], attention_mask=mask[:, :-1],
                                position_ids=pos[..., :-1]).last_hidden_state
            sel = loss_mask.bool()
            logits = self.text_logits(h[:, self.n_img:][sel])     # hidden n_img+j predicts text token j
        return F.cross_entropy(logits.float(), text_ids[sel])

    def text_loss(self, ids):
        """Ordinary next-token loss on plain text (keeps the language ability)."""
        with self.autocast():
            h = self.train_body(input_ids=ids[:, :-1]).last_hidden_state
            logits = self.text_logits(h)
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))

    @torch.no_grad()
    def describe(self, codes, question="Describe this image.\n", max_new=40):
        """Greedy text answer about images `codes` (B, 256)."""
        was_training = self.model.training
        self.model.eval()
        B, eos = codes.shape[0], self.tokenizer.eos_token_id
        q = self.tokenizer.encode(question, add_special_tokens=False)
        text = torch.tensor([q] * B, device=self.device)
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        for _ in range(max_new):
            ids, mask, pos = self.build_i2t(codes, text, torch.ones_like(text))
            with self.autocast():
                h = self.model.model(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state[:, -1]
            nxt = self.text_logits(h.float()).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
            text = torch.cat([text, nxt[:, None]], 1)
            done |= nxt == eos
            if done.all():
                break
        if was_training:
            self.model.train()
        return [self.tokenizer.decode([t for t in row[len(q):].tolist() if t != eos]).strip() for row in text]

    @torch.no_grad()
    def generate(self, labels=None, cfg=4.0, temperature=1.0, top_k=0, on_token=None, prompts=None):
        """labels: list of label indices, or prompts: list of any texts -> codes (B, 256).
        KV cache + classifier-free guidance (the unconditional prompt is the training one).
        on_token(i, codes_so_far) is called after each token (for progress / videos)."""
        was_training = self.model.training
        self.model.eval()
        if prompts is not None:
            B = len(prompts)
            pids, pmask = self.encode_texts(list(prompts) + [self.uncond_prompt] * B)
            ids, mask, pos = self.build_inputs(None, prompt_ids=pids, prompt_mask=pmask)
        else:
            B = len(labels)
            lab = torch.tensor(list(labels) + [self.uncond_idx] * B, device=self.device)
            ids, mask, pos = self.build_inputs(lab)
        start = pos[..., -1] if not self.rope_2d else pos[0, :, -1]

        with self.autocast():
            out = self.model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        codes = torch.zeros(B, self.n_img, dtype=torch.long, device=self.device)

        for i in range(self.n_img):
            logits = self.image_logits(h.float())
            cond, unc = logits[:B], logits[B:]
            l = (unc + cfg * (cond - unc)) / max(temperature, 1e-5)
            if top_k:
                kth = l.topk(top_k, dim=-1).values[:, -1:]
                l = l.masked_fill(l < kth, float("-inf"))
            c = torch.multinomial(F.softmax(l, -1), 1).squeeze(-1)
            codes[:, i] = c
            if on_token is not None:
                on_token(i, codes)
            if i == self.n_img - 1:
                break
            mask = torch.cat([mask, torch.ones(2 * B, 1, device=self.device, dtype=torch.long)], 1)
            with self.autocast():
                out = self.model.model(input_ids=(c + self.code_start).repeat(2).unsqueeze(1),
                                       attention_mask=mask, position_ids=self.image_positions(start, i, i + 1),
                                       past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]

        if was_training:
            self.model.train()
        return codes

    # ------------------------------------------------------------------ save / load
    def save_weights(self, path):
        """Inference-only weights in bf16 (half the size, no optimizer state)."""
        torch.save({k: t.to(torch.bfloat16) for k, t in self.model.state_dict().items()}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load_weights(self, path):
        sd = torch.load(path, map_location=self.device)
        self.model.load_state_dict({k: t.float() for k, t in sd.items()})

    @classmethod
    def load(cls, run_dir, device=None, weights="best_model_bf16.pt"):
        """Rebuild a trained model from a run folder (run_config.json + weights)."""
        if device is None:
            device = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
        with open(os.path.join(run_dir, "run_config.json")) as f:
            m = json.load(f)["model"]
        lm = cls(m["llm_id"], m["prompts"], m["uncond_prompt"], m["codebook"], m["grid"],
                 device=device, pretrained=False, rope_2d=m.get("rope_2d", False))
        lm.load_weights(os.path.join(run_dir, weights))
        lm.model.eval()
        return lm
