"""Difix-ref on a 16 GB Apple-silicon laptop (MPS, float16, bounded memory). pipeline/lite/MACGEN.md has the numbers.

Same model and settings as pipeline/genfill/difix.py (nvidia/difix_ref, one step, "remove degradation", t = 199,
guidance 0), with the memory cut from about 13 GB (Studio) to about 4-5 GB:
  - the prompt is fixed, so its CLIP embedding is computed once and the text encoder (0.7 GB fp16) is dropped;
  - the decoder's encoder skips are cut to the render only (the reference half of the batch was decoded and thrown
    away; the result is bit-identical, see `render_only_decode`);
  - self-attention (render + reference tokens jointly, 18k tokens at 1024x576) runs in query chunks (`--attn chunk`,
    default), so no 18k x 18k score matrix is ever held for all heads at once;
  - the allocator's high-water mark is capped (PYTORCH_MPS_HIGH_WATERMARK_RATIO, set before torch is imported).
Licence: weights nvidia/difix_ref (pinned revision REV) and the code in third_party/Difix3D-c76edc5 are under the
NVIDIA License, research and non-commercial use only (SD-Turbo community licence inherited): THIRD_PARTY.md.

    OMP_NUM_THREADS=2 nice -n 10 $VENV/bin/python -m pipeline.genfill.difix_mac bench --size 1024x576 --minutes 5
"""
import os

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.45")   # of the recommended max working set (11.85 GiB on the 16 GB Air): a 5.33 GiB cap (1280x704 needs 0.55)
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.35")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json, sys, time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

THIRD = Path(os.environ.get("DASHSPLAT_THIRD", os.path.expanduser("~/orca/dashsplat-work/third_party")))
DIFIX_SRC = THIRD / "Difix3D-c76edc5" / "src"
REPO_ID = "nvidia/difix_ref"
REV = "d4830559772a5795c9d136302c5b197d6418d3fb"
PROMPT = "remove degradation"


class ChunkedAttn:
    """diffusers AttnProcessor2_0, with the queries in chunks of `chunk` tokens: scores are heads x chunk x keys
    (5 x 2048 x 18432 = 0.38 GB in fp16 at 1024x576) instead of heads x 18k x 18k."""

    def __init__(self, chunk=4096):
        self.chunk = chunk

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, scale=1.0, **kw):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        nd = hidden_states.ndim
        if nd == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        B, N, _ = hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, N, B)
            attention_mask = attention_mask.view(B, attn.heads, -1, attention_mask.shape[-1])
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        q = attn.to_q(hidden_states)
        ctx = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        if encoder_hidden_states is not None and attn.norm_cross:
            ctx = attn.norm_encoder_hidden_states(ctx)
        k, v = attn.to_k(ctx), attn.to_v(ctx)
        bq = q.shape[0]
        hd = k.shape[-1] // attn.heads
        q = q.view(bq, -1, attn.heads, hd).transpose(1, 2)
        k = k.view(bq, -1, attn.heads, hd).transpose(1, 2)
        v = v.view(bq, -1, attn.heads, hd).transpose(1, 2)
        if q.shape[2] <= self.chunk:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        else:
            o = torch.empty_like(q)
            for i in range(0, q.shape[2], self.chunk):
                o[:, :, i:i + self.chunk] = F.scaled_dot_product_attention(q[:, :, i:i + self.chunk], k, v, attn_mask=attention_mask)
        o = o.transpose(1, 2).reshape(bq, -1, attn.heads * hd).to(q.dtype)
        o = attn.to_out[1](attn.to_out[0](o))
        if nd == 4:
            o = o.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            o = o + residual
        return o / attn.rescale_output_factor


def render_only_decode(vae):
    """the decoder adds the encoder's skip activations of both images to a batch-1 latent and so decodes the
    reference too (then discarded): keep only the render's skips (exact: every later layer is per-sample)"""
    decode, dec = vae.decode, vae.decoder

    def f(z, *a, **kw):
        skip = dec.incoming_skip_acts
        dec.incoming_skip_acts = [x[:1] for x in skip]
        try:
            return decode(z, *a, **kw)
        finally:
            dec.incoming_skip_acts = None
            vae.encoder.current_down_blocks = None

    vae.decode = f


def per_sample_encode(vae):
    """encode the render and the reference one at a time (halves the encoder's full-resolution activations) and
    keep only the render's skip activations for the decoder (the reference's were only ever discarded). The
    latent distribution is the concatenation, so sampling it with the same generator gives the same latents."""
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    from diffusers.models.modeling_outputs import AutoencoderKLOutput
    encode = vae.encode

    def f(x, *a, **kw):
        params, skips = [], None
        for i in range(x.shape[0]):
            params.append(encode(x[i:i + 1], *a, **kw).latent_dist.parameters)
            if i == 0:
                skips = vae.encoder.current_down_blocks
            vae.encoder.current_down_blocks = None
        vae.encoder.current_down_blocks = skips
        return AutoencoderKLOutput(latent_dist=DiagonalGaussianDistribution(torch.cat(params)))

    vae.encode = f


def mem():
    return dict(driver_gb=round(torch.mps.driver_allocated_memory() / 1e9, 2), tensor_gb=round(torch.mps.current_allocated_memory() / 1e9, 2))


class MacDifix:
    """fix(render uint8 HxWx3, ref uint8 HxWx3 (any size: resized to the render's), timestep) -> uint8 HxWx3.
    Sizes that are not multiples of 64 are padded by edge replication and cropped back."""

    def __init__(self, attn="chunk", chunk=2048, vae_tiling=False, empty_cache=False, dtype=torch.float16):
        sys.path.insert(0, str(DIFIX_SRC))
        from pipeline_difix import DifixPipeline
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.dtype = dtype
        pipe = DifixPipeline.from_pretrained(REPO_ID, revision=REV, trust_remote_code=True, torch_dtype=dtype)
        pipe.set_progress_bar_config(disable=True)
        with torch.no_grad():
            ids = pipe.tokenizer(PROMPT, padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True,
                                 return_tensors="pt").input_ids
            self.embeds = pipe.text_encoder(ids)[0].to(self.dev, dtype)
        pipe.text_encoder = None
        emb = self.embeds
        pipe.encode_prompt = lambda *a, **k: (emb, None)   # fixed prompt: no text encoder at run time
        pipe.unet.to(self.dev)
        pipe.vae.to(self.dev)
        if attn == "chunk":
            pipe.unet.set_attn_processor(ChunkedAttn(chunk))
            pipe.vae.set_attn_processor(ChunkedAttn(chunk))
        elif attn == "slice":
            pipe.enable_attention_slicing(1)
        if vae_tiling:
            pipe.vae.enable_tiling()
        render_only_decode(pipe.vae)
        per_sample_encode(pipe.vae)
        from peft.tuners.lora import LoraLayer
        for mod in pipe.vae.modules():   # the VAE's 43 LoRA layers folded into their base weights (1-level differences)
            if isinstance(mod, LoraLayer):
                mod.merge()
        self.pipe, self.empty_cache = pipe, empty_cache
        self.peak = mem()

    @torch.no_grad()
    def __call__(self, render, ref, timestep=199, seed=0):
        from PIL import Image
        h, w = render.shape[:2]
        H, W = -(-h // 64) * 64, -(-w // 64) * 64
        if ref.shape[:2] != (h, w):
            import cv2
            ref = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)
        pad = lambda x: np.pad(x, ((0, H - h), (0, W - w), (0, 0)), mode="edge") if (H, W) != (h, w) else x  # noqa: E731
        g = torch.Generator("cpu").manual_seed(seed)
        out = self.pipe(prompt_embeds=self.embeds, image=Image.fromarray(pad(render)), ref_image=Image.fromarray(pad(ref)),
                        height=H, width=W, num_inference_steps=1, timesteps=[int(timestep)], guidance_scale=0.0,
                        generator=g, output_type="np").images[0]
        m = mem()
        self.peak = {k: max(self.peak[k], m[k]) for k in m}
        if self.empty_cache:
            torch.mps.empty_cache()
        return np.clip(out[:h, :w] * 255 + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ bench
def rss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # macOS: bytes


def watchdog():
    p = Path.home() / ".cache/resource-watchdog/status"
    return p.read_text().strip() if p.exists() else ""


def bench(a):
    import cv2
    W, H = map(int, a.size.split("x"))
    if a.render and a.ref:
        x, r = cv2.imread(a.render)[:, :, ::-1], cv2.imread(a.ref)[:, :, ::-1]
    else:
        x = cv2.imread(str(DIFIX_SRC.parent / "assets/example_input.png"))[:, :, ::-1]
        r = cv2.imread(str(DIFIX_SRC.parent / "assets/example_ref.png"))[:, :, ::-1]
    x, r = [np.ascontiguousarray(cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA)) for v in (x, r)]
    t = time.time()
    m = MacDifix(attn=a.attn, chunk=a.chunk, vae_tiling=a.vae_tiling, empty_cache=a.empty_cache)
    load_s = time.time() - t
    times, log = [], []
    t_end = time.time() + a.minutes * 60
    i = 0
    while time.time() < t_end or i < 3:
        torch.mps.synchronize()
        t0 = time.perf_counter()
        y = m(x, r, timestep=a.timestep)
        torch.mps.synchronize()
        dt = time.perf_counter() - t0
        times.append(dt)
        if i % 10 == 0:
            log.append(dict(i=i, s=round(dt, 3), elapsed=round(time.time() - t + load_s, 1), **mem(), wd=watchdog()[:80]))
            print(json.dumps(log[-1]), flush=True)
        i += 1
    tt = np.array(times[2:])
    n = len(tt)
    res = dict(size=[W, H], attn=a.attn, chunk=a.chunk, vae_tiling=a.vae_tiling, empty_cache=a.empty_cache,
               load_s=round(load_s, 1), first_s=round(times[0], 2), frames=len(times),
               s_median=round(float(np.median(tt)), 3), s_mean=round(float(tt.mean()), 3),
               s_first_quarter=round(float(np.median(tt[: max(n // 4, 1)])), 3), s_last_quarter=round(float(np.median(tt[-max(n // 4, 1):])), 3),
               peak=m.peak, max_rss_gb=round(rss_gb(), 2), minutes=a.minutes, watchdog_start=log[0]["wd"] if log else "",
               watchdog_end=watchdog()[:80], nan=bool(np.isnan(y.astype("f")).any()), log=log)
    print(json.dumps({k: v for k, v in res.items() if k != "log"}), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        cv2.imwrite(str(Path(a.out).with_suffix(".jpg")), y[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench"])
    ap.add_argument("--size", default="1024x576")
    ap.add_argument("--minutes", type=float, default=0.5)
    ap.add_argument("--attn", default="chunk", choices=["chunk", "sdpa", "slice"])
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--vae-tiling", action="store_true")
    ap.add_argument("--empty-cache", action="store_true")
    ap.add_argument("--timestep", type=int, default=199)
    ap.add_argument("--render")
    ap.add_argument("--ref")
    ap.add_argument("--out")
    bench(ap.parse_args())
