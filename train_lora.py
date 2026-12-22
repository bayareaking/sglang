"""SDXL LoRA post-training minimal script (MPS / Apple Silicon friendly).

Usage:
    python train_lora.py --steps 200 --output ./lora-out
    python train_lora.py --steps 30 --smoke   # quick verification run

Trains LoRA adapters on the SDXL UNet only; VAE and both text encoders
are frozen. Dataset: lambdalabs/pokemon-blip-captions subset (public,
compliant) - swap in your own image/caption folder with --data_dir.
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, StableDiffusionXLPipeline
from peft import LoraConfig
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    p.add_argument("--data_dir", default=None, help="folder with .jpg/.png + same-name .txt captions")
    p.add_argument("--output", default="./lora-out")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="fewer steps, report timing")
    return p.parse_args()


class CaptionDataset(Dataset):
    def __init__(self, items, resolution):
        self.items = items
        self.tf = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, caption = self.items[i]
        return self.tf(img.convert("RGB")), caption


def load_items(args):
    if args.data_dir:
        items = []
        for f in sorted(os.listdir(args.data_dir)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                txt = os.path.join(args.data_dir, os.path.splitext(f)[0] + ".txt")
                caption = open(txt).read().strip() if os.path.exists(txt) else "a photo"
                items.append((Image.open(os.path.join(args.data_dir, f)), caption))
        return items
    from datasets import load_dataset
    ds = load_dataset("diffusers/dog-example", split="train")
    items = [(ds[i]["image"], "a photo of sks dog") for i in range(len(ds))]
    print(f"loaded {len(items)} dog-example images")
    return items


def main():
    args = parse_args()
    if args.smoke:
        args.steps = min(args.steps, 30)
    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device={device} steps={args.steps} rank={args.rank} res={args.resolution}")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, variant="fp16", use_safetensors=True
    )
    unet, vae = pipe.unet, pipe.vae
    text_encoders = [pipe.text_encoder, pipe.text_encoder_2]
    tokenizers = [pipe.tokenizer, pipe.tokenizer_2]
    for m in [vae] + text_encoders:
        m.requires_grad_(False)
        m.to(device, dtype=torch.bfloat16)
    unet.requires_grad_(False)
    unet.to(device, dtype=torch.bfloat16)
    unet.enable_gradient_checkpointing()

    lora_config = LoraConfig(
        r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_config)
    # LoRA params in fp32 for stable optimizer steps on MPS
    for n, p in unet.named_parameters():
        if "lora" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
    trainable = [p for p in unet.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M")
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    scheduler = DDPMScheduler.from_pretrained(args.model, subfolder="scheduler")

    items = load_items(args)
    dl = DataLoader(CaptionDataset(items, args.resolution), batch_size=args.batch, shuffle=True)
    data_iter = iter(dl)

    def encode_prompt(captions):
        embeds, pooled = [], None
        for tok, enc in zip(tokenizers, text_encoders):
            ids = tok(captions, padding="max_length", max_length=tok.model_max_length,
                      truncation=True, return_tensors="pt").input_ids.to(device)
            out = enc(ids, output_hidden_states=True)
            embeds.append(out.hidden_states[-2])
            pooled = out[0]
        return torch.cat(embeds, dim=-1), pooled

    step, micro, losses, t0 = 0, 0, [], time.time()
    while step < args.steps:
        try:
            pixels, captions = next(data_iter)
        except StopIteration:
            data_iter = iter(dl)
            pixels, captions = next(data_iter)
        pixels = pixels.to(device, dtype=torch.bfloat16)
        with torch.no_grad():
            latents = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
            prompt_embeds, pooled = encode_prompt(list(captions))
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, scheduler.config.num_train_timesteps,
                                  (latents.shape[0],), device=device).long()
        noisy = scheduler.add_noise(latents, noise, timesteps)
        time_ids = torch.tensor([[args.resolution, args.resolution, 0, 0,
                                  args.resolution, args.resolution]],
                                device=device, dtype=torch.bfloat16)
        pred = unet(noisy, timesteps, prompt_embeds,
                    added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}).sample
        loss = F.mse_loss(pred.float(), noise.float()) / args.grad_accum
        loss.backward()
        losses.append(loss.item() * args.grad_accum)
        micro += 1
        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 5 == 0 or step == 1:
                recent = losses[-args.grad_accum * 5:]
                print(f"step {step}/{args.steps} loss={sum(recent)/len(recent):.4f} "
                      f"elapsed={time.time()-t0:.0f}s", flush=True)
    elapsed = time.time() - t0
    print(f"done {args.steps} steps in {elapsed:.0f}s ({elapsed/args.steps:.1f}s/step) "
          f"first_loss={sum(losses[:20])/len(losses[:20]):.4f} "
          f"last_loss={sum(losses[-20:])/len(losses[-20:]):.4f}")

    os.makedirs(args.output, exist_ok=True)
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict
    sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    pipe.save_lora_weights(args.output, unet_lora_layers=sd)
    print(f"saved LoRA to {args.output}")

    # generation check
    pipe.to(device)
    img = pipe("a cute cartoon creature, vibrant colors", num_inference_steps=20,
               height=512, width=512).images[0]
    img.save(os.path.join(args.output, "sample.png"))
    print(f"saved sample to {args.output}/sample.png")


if __name__ == "__main__":
    main()
