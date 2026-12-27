<div align="center">

<img src="https://raw.githubusercontent.com/SillySilk/LoraForge/civitai-assets/hero.png" alt="LoRA Forge" width="100%">

# LoRA Forge

### A free, local, one-click LoRA trainer — hand-tuned for **Anima**, **Krea 2** and **MOSS-Image**

[![License: MIT](https://img.shields.io/badge/License-MIT-d4af37.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Windows-blue)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76b900)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-3776ab)

**Point it at a folder of images, name your character, hit Train.**
No subscriptions, no queues, no uploading your dataset to someone else's server.

[**🧩 Companion: Image Sort Forge**](https://github.com/SillySilk/image-sort-forge)

</div>

---

## ✨ Why LoRA Forge

It's **not** a general-purpose tool with every model bolted on. It supports a short list of models and tunes each one properly: pick **Anima**, **Krea 2** or **MOSS-Image** and the training config is **hand-tuned for that model**, so you get strong results without becoming a hyperparameter expert.

A true **one-click pipeline** — **Auto-Tag → Describe → Combine → Train** — with everything dialed in.

<div align="center">
<img src="https://raw.githubusercontent.com/SillySilk/LoraForge/civitai-assets/home.png" alt="Home cockpit" width="80%">
</div>

## 🚀 What it does

| | |
|---|---|
| **🏷 Auto-Tag (WD14)** | Fast, accurate booru-style tags for every image. |
| **📝 Describe** | Natural-language captions that capture what tags miss. JoyCaption by default; pick a lighter model in Setup if your GPU is smaller. |
| **🧩 Combine** | Merges both into clean, training-ready captions. |
| **🔥 Train** | Kicks off training with that model's tuned settings already set. |
| **🎭 Name Cast** | Name the people in your set once; trigger words stay consistent across the whole dataset. |
| **📍 Who's who (MOSS)** | Name each person in a few photos and the rest are matched by face. Someone whose face can't be read (a drawing, a turned head) is matched by looks against their solo pictures, and strangers can be marked Unknown man or Unknown woman. **Check the boxes** shows every picture with its boxes and names drawn on it, what each box says, and exactly what MOSS trains on. **Follow the run** on the Dataset tab shows them as they are made. **Edit in MOSS Layout** opens a picture's boxes in the [MOSS Layout](https://github.com/SillySilk/sd-forge-moss-layout) tab of Forge; press Save JSON there, then **Bring back my edits**. If a description leaves the names out, **Rerun names** looks at that one picture again for nothing but who is who, and writes it again. **Check the names** in Who's who does that look for the whole set. MOSS then trains on *who is where* in every picture. Uses InsightFace's `buffalo_l` files, the ones Forge's face tools download. |
| **📦 Batch** | Queue multiple LoRAs and walk away — unattended, survives a restart. |
| **🧰 Low-VRAM mode** | Reaches smaller cards (down to ~8 GB) at the same quality, just slower. |

<div align="center">
<img src="https://raw.githubusercontent.com/SillySilk/LoraForge/civitai-assets/dataset.png" alt="Dataset gallery" width="49%">
<img src="https://raw.githubusercontent.com/SillySilk/LoraForge/civitai-assets/characters.png" alt="Name Cast" width="49%">
<img src="https://raw.githubusercontent.com/SillySilk/LoraForge/civitai-assets/train.png" alt="Train tab" width="49%">
<img src="https://raw.githubusercontent.com/SillySilk/LoraForge/civitai-assets/batch.png" alt="Batch queue" width="49%">
<img src="https://raw.githubusercontent.com/SillySilk/LoraForge/civitai-assets/caption.png" alt="Caption tab" width="49%">
</div>

## 🧩 Pairs with Image Sort Forge

Start clean: **[Image Sort Forge](https://github.com/SillySilk/image-sort-forge)** sorts a pile of scraped images into subject bins and renames them `NAME_SERIAL_CATEGORY` — the exact convention LoRA Forge reads to pre-fill **Name Cast** automatically. Sort and name once; LoRA Forge carries it the rest of the way.

## ⚡ Quick start

```bat
install.bat   :: one-time — builds a self-contained .venv with the full stack
launch.bat    :: start training
```

`install.bat` finds or downloads a compatible Python (3.10/3.11), builds an isolated `.venv`, and installs everything (PySide6 GUI, PyTorch with the right CUDA build for your GPU, the Kohya `sd-scripts` backend). No system-wide Python changes.

> **RTX 50-series (Blackwell) note** — 50-series cards need the **CUDA 12.8** PyTorch build; the standard CUDA 12.1 build fails at training time with `CUDA error: no kernel image is available for execution on the device`. The installer detects 50-series cards and picks the right build automatically. If you installed before this fix (or moved the install to a new GPU), open **Setup → PyTorch Runtime → Upgrade PyTorch** — it auto-selects the CUDA 12.8 build on 50-series cards. Manual equivalent:
> ```
> .venv\Scripts\python -m pip install --upgrade "torch>=2.7" torchvision --index-url https://download.pytorch.org/whl/cu128
> ```
> All other generations (GTX 900 through RTX 40-series) are covered by the default CUDA 12.1 build — don't switch older cards to cu128; pre-Turing GPUs aren't included in those wheels.

<div align="center">
<img src="https://raw.githubusercontent.com/SillySilk/LoraForge/civitai-assets/setup.png" alt="Setup tab" width="80%">
</div>

## 📋 Requirements

- **Windows** + an **NVIDIA GPU with a recent driver** (CUDA). There's no CPU/AMD path — training needs CUDA.
- **~16 GB VRAM** comfortable. For Anima, a low-VRAM mode reaches smaller cards (**8 GB is the practical floor**); MOSS-Image needs **12 GB** and picks its own memory settings.
- **The model files for the model you train** — the Setup tab can auto-detect them from a models folder.
- **Anima** — three files:
  - DiT checkpoint — `anima-base-v1.0.safetensors`
  - Qwen3 text encoder — `qwen_3_06b_base.safetensors`
  - Qwen-Image VAE — `qwen_image_vae.safetensors`

  From Hugging Face: [`circlestone-labs/Anima`](https://huggingface.co/circlestone-labs/Anima).
- **MOSS-Image** — the MOSS-Image Base checkpoint, its text encoder and VAE, from [`OpenMOSS-Team/MOSS-Image-Base`](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base).
- **Krea 2** — trains through a stock [OneTrainer](https://github.com/Nerogar/OneTrainer) install; the Setup tab points LoRA Forge at it and fetches the Krea 2 Raw weights.
- First install downloads ~2.5 GB (a self-contained Python + PyTorch stack).

> **Why NVIDIA-only? (no AMD on Windows)** — LoRA Forge trains through PyTorch + Kohya's `sd-scripts`, and that stack only has a working GPU path on **NVIDIA/CUDA on Windows**. AMD's equivalent (ROCm) is **Linux-only** — there are no Windows ROCm builds of PyTorch — so there's no supported way to run the training backend on an AMD card under Windows. The only experimental option is **ZLUDA** (a CUDA-translation layer), but it's unproven for training workloads like this and would be fragile; **DirectML** exists but is too slow and incomplete for this kind of training. But I'll keep looking at it, and if I find a way to wire it in, I will.

## 💛 Free & open source

100% free. No paid tier, no credits, no Buzz, no catch. MIT licensed — install it, use it, train as many LoRAs as you want.

---

<div align="center">

**Built for the LoRA community. Forge something great.** 🔥

</div>
