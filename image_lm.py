"""
ImageLM: a text LLM with an image vocabulary added, so it can generate images
as sequences of VQ tokens.

    sequence = [left-padded prompt] [IMG_START] [256 image tokens]

    lm = ImageLM("Qwen/Qwen2.5-0.5B", prompts, "a photo")     # fresh, for training
    loss = lm.loss(codes, labels, cfg_dropout=0.1)
    codes = lm.generate([0, 1, 2])

    lm = ImageLM.load("runs/qwen05b_v2")                       # trained, for inference
"""

import contextlib
import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

class ImageLM:
    def __init__(self, llm_id, prompts, uncond_prompt, codebook=16384, grid=16,
                 device="cuda", grad_checkpointing=False, pretrained=True):
        self.llm_id, self.prompts, self.uncond_prompt = llm_id, list(prompts), uncond_prompt
        self.codebook, self.grid, self.n_img = codebook, grid, grid * grid
        self.device = device
        # bf16 autocast on CUDA; plain fp32 elsewhere (Mac / CPU)
        self.autocast = ((lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda"
                         else contextlib.nullcontext)

        self.tokenizer = AutoTokenizer.from_pretrained(llm_id)
        if pretrained:
            self.model = AutoModelForCausalLM.from_pretrained(llm_id, torch_dtype=torch.float32)
        else:  # architecture only; weights come from a saved state dict
            self.model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(llm_id),
                                                          torch_dtype=torch.float32)
        self.model.to(device)

        # Image token k  ->  id CODE_START + k ;  IMG_START right after them
        self.code_start = len(self.tokenizer)
        self.img_start_id = self.code_start + codebook
        old_rows = self.model.get_input_embeddings().weight.shape[0]
        self.model.resize_token_embeddings(self.img_start_id + 1, pad_to_multiple_of=64)
        if pretrained:
            with torch.no_grad():  # new rows start near the average existing embedding
                emb = self.model.get_input_embeddings().weight
                mean, std = emb[:old_rows].mean(0), emb[:old_rows].std(0)
                new = emb[self.code_start:self.img_start_id + 1]
                new.copy_(mean + torch.randn_like(new) * std * 0.1)

        if grad_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.config.use_cache = False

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
                "codebook": self.codebook, "grid": self.grid}

    # ------------------------------------------------------------------ core
    def build_inputs(self, labels, codes=None):
        B = labels.shape[0]
        ids = torch.cat([self.prompt_ids[labels],
                         torch.full((B, 1), self.img_start_id, device=self.device)], 1)
        mask = torch.cat([self.prompt_mask[labels],
                          torch.ones(B, 1, device=self.device, dtype=torch.long)], 1)
        if codes is not None:
            ids = torch.cat([ids, codes + self.code_start], 1)
            mask = torch.cat([mask, torch.ones_like(codes)], 1)
        pos = (mask.cumsum(1) - 1).clamp(min=0)   # padding does not shift positions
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
            h = self.model.model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1],
                                 position_ids=pos[:, :-1]).last_hidden_state
            logits = self.image_logits(h[:, self.p_len:])   # position of IMG_START predicts token 0
        return F.cross_entropy(logits.float().reshape(-1, self.codebook), codes.reshape(-1))

    @torch.no_grad()
    def generate(self, labels, cfg=4.0, temperature=1.0, top_k=0, on_token=None):
        """labels: list of label indices -> codes (B, 256). KV cache + classifier-free guidance.
        on_token(i, codes_so_far) is called after each token (for progress / videos)."""
        was_training = self.model.training
        self.model.eval()
        B = len(labels)
        lab = torch.tensor(list(labels) + [self.uncond_idx] * B, device=self.device)
        ids, mask, pos = self.build_inputs(lab)

        with self.autocast():
            out = self.model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        next_pos = pos[:, -1:] + 1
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
                                       attention_mask=mask, position_ids=next_pos,
                                       past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
            next_pos = next_pos + 1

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
                 device=device, pretrained=False)
        lm.load_weights(os.path.join(run_dir, weights))
        lm.model.eval()
        return lm