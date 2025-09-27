# IML-Spikeformer

## Input-aware Multi-Level Spiking Transformer for Speech Processing

This repository provides the official implementation of **IML-Spikeformer**, a novel spiking Transformer architecture specifically designed for large-scale speech processing tasks. This work is significant as it marks the **first** successful application of a spiking Transformer architecture to large-scale speech processing.

The paper has been published in **TNNLS** (IEEE Transactions on Neural Networks and Learning Systems).

* **[Paper on arXiv: 2507.07396](https://arxiv.org/abs/2507.07396)**

---

## 🚀 Key Innovations

The core of IML-Spikeformer is the **Input-aware Multi-Level Spike (IMLS) firing mechanism**, which resolves key challenges in applying Spiking Neural Networks (SNNs) to complex, large-scale tasks.

| Innovation | Benefit |
| :--- | :--- |
| **IMLS Mechanism** | Simulates multi-timestep spike firing within a single timestep, enabling **efficient training** without the high computational overhead typically associated with multi-timestep SNNs. |
| **Spike-Driven Inference** | Guarantees **pure spike-driven computation** during inference, leading to superior energy efficiency on neuromorphic hardware. |
| **HD-RepSSA** | A specialized Reparameterized Spiking Self-Attention module that captures multi-scale temporal dependencies in speech signals with enhanced precision. |

---


## ⚙️ Installation

This project is built on top of the popular **ESPnet** toolkit.

### 1. Install ESPnet

First, install ESPnet by following the official [installation guide](https://espnet.github.io/espnet/installation.html).

### 2. Integrate IML-Spikeformer Modules

After installing ESPnet, integrate the custom IML-Spikeformer components into the ESPnet structure:

1.  **Move the spiking modules directory:**
    ```bash
    mv src/Spike_driven/ espnet/espnet2/asr/encoder/Spike_driven/
    ```
2.  **Replace the ASR task definition file:**
    ```bash
    cp src/asr.py espnet/espnet2/tasks/asr.py
    ```

---

## 🏃 Usage and Checkpoints

### Pre-trained Checkpoint

The official pre-trained checkpoint for the **LibriSpeech** model is available for easy access:

* **[Hugging Face Checkpoint: Poookeman/IML-Spikeformer](https://huggingface.co/Poookeman/IML-Spikeformer)**

### Training/Running on LibriSpeech

To train or run the model on LibriSpeech:

1.  **Configuration:** Use the provided YAML configuration file:
    ```
    src/conf/Librispeech/train_asr_Q_transformer3_HierDecayv2.yaml
    ```
2.  **Run Script:** Replace the default ESPnet run script:
    ```bash
    cp src/run.sh espnet/egs2/librispeech/asr1/run.sh
    ```
3.  **Execution:** Run the standard ESPnet training process using the updated `run.sh` script.

---

## 📖 Citation

If you use this work or the associated code in your research, please cite our paper:

```bibtex
@article{song2025iml,
  title={IML-Spikeformer: Input-aware Multi-Level Spiking Transformer for Speech Processing},
  author={Song, Zeyang and Zhang, Shimin and Chou, Yuhong and Wu, Jibin and Li, Haizhou},
  journal={arXiv preprint arXiv:2507.07396},
  year={2025}
}
