"""
LlamaGen VQ-16 image tokenizer (MIT license), inference only.
256x256 image <-> 16x16 grid of codes from a 16384-entry codebook.
Layer names must match the checkpoint, so do not rename anything.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

CODEBOOK = 16384
GRID = 16


def swish(x):
    return x * torch.sigmoid(x)


def Norm(c):
    return nn.GroupNorm(num_groups=32, num_channels=c, eps=1e-6, affine=True)


class ResnetBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.in_channels, self.out_channels = cin, cout
        self.norm1 = Norm(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.norm2 = Norm(cout)
        self.dropout = nn.Dropout(0.0)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        if cin != cout:
            self.nin_shortcut = nn.Conv2d(cin, cout, 1, 1, 0)

    def forward(self, x):
        h = self.conv1(swish(self.norm1(x)))
        h = self.conv2(self.dropout(swish(self.norm2(h))))
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = Norm(c)
        self.q = nn.Conv2d(c, c, 1)
        self.k = nn.Conv2d(c, c, 1)
        self.v = nn.Conv2d(c, c, 1)
        self.proj_out = nn.Conv2d(c, c, 1)

    def forward(self, x):
        h = self.norm(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        b, c, hh, ww = q.shape
        q = q.reshape(b, c, hh * ww).permute(0, 2, 1)
        k = k.reshape(b, c, hh * ww)
        w = F.softmax(torch.bmm(q, k) * (c ** -0.5), dim=2)
        v = v.reshape(b, c, hh * ww)
        h = torch.bmm(v, w.permute(0, 2, 1)).reshape(b, c, hh, ww)
        return x + self.proj_out(h)


class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 2, 0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x):
        x = F.interpolate(x.float(), scale_factor=2.0, mode="nearest").to(x.dtype)
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self, ch=128, ch_mult=(1, 1, 2, 2, 4), num_res_blocks=2, z_channels=256):
        super().__init__()
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.conv_in = nn.Conv2d(3, ch, 3, 1, 1)
        in_ch_mult = (1,) + tuple(ch_mult)
        self.conv_blocks = nn.ModuleList()
        for i in range(self.num_resolutions):
            blk = nn.Module()
            res, attn = nn.ModuleList(), nn.ModuleList()
            block_in, block_out = ch * in_ch_mult[i], ch * ch_mult[i]
            for _ in range(num_res_blocks):
                res.append(ResnetBlock(block_in, block_out))
                block_in = block_out
                if i == self.num_resolutions - 1:
                    attn.append(AttnBlock(block_in))
            blk.res, blk.attn = res, attn
            if i != self.num_resolutions - 1:
                blk.downsample = Downsample(block_in)
            self.conv_blocks.append(blk)
        self.mid = nn.ModuleList([ResnetBlock(block_in, block_in), AttnBlock(block_in),
                                  ResnetBlock(block_in, block_in)])
        self.norm_out = Norm(block_in)
        self.conv_out = nn.Conv2d(block_in, z_channels, 3, 1, 1)

    def forward(self, x):
        h = self.conv_in(x)
        for i, blk in enumerate(self.conv_blocks):
            for j in range(self.num_res_blocks):
                h = blk.res[j](h)
                if len(blk.attn) > 0:
                    h = blk.attn[j](h)
            if i != self.num_resolutions - 1:
                h = blk.downsample(h)
        for m in self.mid:
            h = m(h)
        return self.conv_out(swish(self.norm_out(h)))


class Decoder(nn.Module):
    def __init__(self, ch=128, ch_mult=(1, 1, 2, 2, 4), num_res_blocks=2, z_channels=256):
        super().__init__()
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        block_in = ch * ch_mult[-1]
        self.conv_in = nn.Conv2d(z_channels, block_in, 3, 1, 1)
        self.mid = nn.ModuleList([ResnetBlock(block_in, block_in), AttnBlock(block_in),
                                  ResnetBlock(block_in, block_in)])
        self.conv_blocks = nn.ModuleList()
        for i in reversed(range(self.num_resolutions)):
            blk = nn.Module()
            res, attn = nn.ModuleList(), nn.ModuleList()
            block_out = ch * ch_mult[i]
            for _ in range(num_res_blocks + 1):
                res.append(ResnetBlock(block_in, block_out))
                block_in = block_out
                if i == self.num_resolutions - 1:
                    attn.append(AttnBlock(block_in))
            blk.res, blk.attn = res, attn
            if i != 0:
                blk.upsample = Upsample(block_in)
            self.conv_blocks.append(blk)
        self.norm_out = Norm(block_in)
        self.conv_out = nn.Conv2d(block_in, 3, 3, 1, 1)

    def forward(self, z):
        h = self.conv_in(z)
        for m in self.mid:
            h = m(h)
        for i, blk in enumerate(self.conv_blocks):
            for j in range(self.num_res_blocks + 1):
                h = blk.res[j](h)
                if len(blk.attn) > 0:
                    h = blk.attn[j](h)
            if i != self.num_resolutions - 1:
                h = blk.upsample(h)
        return self.conv_out(swish(self.norm_out(h)))


class VectorQuantizer(nn.Module):
    def __init__(self, n_e=CODEBOOK, e_dim=8):
        super().__init__()
        self.embedding = nn.Embedding(n_e, e_dim)
        self.register_buffer("codebook_used", torch.zeros(65536))  # in checkpoint, unused

    def codebook(self):
        return F.normalize(self.embedding.weight, p=2, dim=-1)

    def encode(self, z):  # (B, C, H, W) -> (B, H*W)
        B, C, H, W = z.shape
        z = F.normalize(z.permute(0, 2, 3, 1).reshape(-1, C), p=2, dim=-1)
        e = self.codebook()
        d = (z ** 2).sum(1, keepdim=True) + (e ** 2).sum(1) - 2 * z @ e.T
        return d.argmin(1).reshape(B, H * W)

    def lookup(self, idx, H, W):  # (B, H*W) -> (B, C, H, W)
        B = idx.shape[0]
        return self.codebook()[idx].reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()


class VQModel(nn.Module):
    def __init__(self, codebook_size=CODEBOOK, embed_dim=8, z_channels=256):
        super().__init__()
        self.encoder = Encoder(z_channels=z_channels)
        self.decoder = Decoder(z_channels=z_channels)
        self.quantize = VectorQuantizer(codebook_size, embed_dim)
        self.quant_conv = nn.Conv2d(z_channels, embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(embed_dim, z_channels, 1)

    @torch.no_grad()
    def encode_images(self, x):
        """(B, 3, 256, 256) in [-1, 1] -> (B, 256) int64 codes"""
        if x.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = self.encoder(x)          # the heavy part, on tensor cores
            h = h.float()
        else:
            h = self.encoder(x)
        return self.quantize.encode(self.quant_conv(h))  # quantization stays fp32

    @torch.no_grad()
    def decode_codes(self, codes):
        """(B, 256) codes -> list of (256, 256, 3) uint8 arrays"""
        q = self.quantize.lookup(codes, GRID, GRID)
        x = self.decoder(self.post_quant_conv(q))
        x = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        return list(x.permute(0, 2, 3, 1).cpu().numpy())


def load_vq(device):
    path = hf_hub_download("FoundationVision/LlamaGen", "vq_ds16_c2i.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    vq = VQModel()
    res = vq.load_state_dict(ck.get("ema", ck.get("model", ck)), strict=False)
    if res.missing_keys:
        raise RuntimeError(f"VQ checkpoint does not match the architecture: {res.missing_keys}")
    return vq.to(device).eval()
