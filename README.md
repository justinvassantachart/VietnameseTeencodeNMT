# Informal Vietnamese NMT

An end-to-end Neural Machine Translation (NMT) pipeline designed to bridge the gap between chaotic Vietnamese "Teen Code" and standard languages. This project uses **QLoRA fine-tuning** to map informal cultural dialects to structured semantic representations.

---

## Synopsis
Standard NMT models (like Google Translate) don't perform as well on modern Vietnamese "teencode" slang due to:
* **Phonetic Shifts:** `không` → `hok` / `chuyện` → `chiện`
* **Heavy Abbreviations:** `nói gì` → `j` / `biết rồi` → `br`
* **Leetspeak:** `chào` → `c4`0` / `nói → `n0'!`

![Demo](assets/demo.png)

## Technical Architecture

### 1. Data
Since no "Slang-to-English" dataset exists, I curated [my own](https://docs.google.com/spreadsheets/d/1fCHb89Q13HY-QKP--rOdrnEKZwJR8Q_wnQlwoWWXipQ/edit?ouid=100055972102083782074&usp=sheets_home&ths=true)

### 2. Multi-Task Instruction Tuning
The model uses prompt-routing to handle three simultaneous tasks:
* **Slang** → **Standard English**
* **Slang** → **Standard Vietnamese**
* **Standard Vietnamese** → **Slang**

### 3. Hardware-Optimized QLoRA
* **Base Model:** `Qwen-2.5-1.5B` (Chosen for multilingual baseline strength).
* **Quantization:** BitsAndBytes 4-bit NormalFloat (NF4) to fit within 16GB VRAM.
* **Adapters:** LoRA applied to attention mechanisms (`q_proj`, `v_proj`).
* **Hardware Patch:** Mixed-precision (Float16) to bypass Turing-architecture gradient scaler crashes on NVIDIA T4 GPUs.
---

## Demo
[Link](https://huggingface.co/spaces/justinvassantachart/viet-teencode)
---

## To-Do
- [ ] Right now there is just a train data set. Do a 80% 20% split for training, validation, and test sets.
- [ ] 80% 20% split for training, validation, and test sets.

## Tech Stack
* **Libraries:** `transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`.
