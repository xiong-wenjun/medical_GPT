# Medical GPT

A comprehensive project for training Large Language Models (LLMs) to assist humans in solving medical and healthcare-related problems. This project implements the complete training pipeline including pretraining, supervised fine-tuning (SFT), and reinforcement learning (RL).

## 🎯 Project Overview

Medical GPT aims to develop an AI assistant specialized in medical and healthcare domains. The model is trained through multiple stages to ensure it provides accurate, helpful, and safe medical information while understanding the nuances of healthcare communication.

### Key Features

- **Multi-stage Training Pipeline**: Comprehensive training approach including pretraining, supervised fine-tuning, and reinforcement learning
- **Medical Domain Specialization**: Focused on medical and healthcare knowledge
- **Safe and Reliable**: Designed to provide helpful information while maintaining safety standards
- **Scalable Architecture**: Supports various model sizes and configurations

## 🏗️ Training Pipeline

The training process consists of three main stages:

### 1. Pretraining

The foundation stage where the model learns general language understanding and medical domain knowledge.

**Objectives:**
- Learn general language patterns and structures
- Acquire broad medical knowledge from diverse sources
- Build foundational understanding of medical terminology and concepts

**Data Sources:**
- Medical textbooks and literature
- Scientific papers and research articles
- Clinical guidelines and protocols
- General medical knowledge bases
- Public health information

**Key Techniques:**
- Next token prediction
- Masked language modeling
- Large-scale corpus processing
- Distributed training on medical datasets

### 2. Supervised Fine-Tuning (SFT)

Refining the model's behavior to follow instructions and provide helpful medical assistance.

**Objectives:**
- Align model outputs with human expectations
- Improve response quality and relevance
- Teach specific medical task completion
- Enhance conversational abilities

**Training Data:**
- Question-answer pairs from medical contexts
- Clinical case discussions
- Patient-doctor conversation examples
- Medical diagnosis and treatment recommendations
- Health education materials

**Process:**
- Curate high-quality instruction-response pairs
- Fine-tune on medical conversation datasets
- Validate outputs against medical standards
- Iterative refinement with expert feedback

### 3. Reinforcement Learning (RL)

Optimizing the model to generate more helpful, accurate, and safe responses.

**Objectives:**
- Maximize helpfulness and accuracy
- Minimize harmful or misleading information
- Align with medical ethics and safety guidelines
- Improve response coherence and relevance

**Techniques:**
- Reinforcement Learning from Human Feedback (RLHF)
- Reward modeling based on medical accuracy
- Proximal Policy Optimization (PPO)
- Direct Preference Optimization (DPO)

**Reward Criteria:**
- Medical accuracy and factual correctness
- Clarity and understandability
- Safety and appropriate disclaimers
- Empathy and professional tone
- Avoidance of harmful advice

## 📋 Requirements

### Hardware Requirements
- GPU with at least 16GB VRAM (NVIDIA recommended)
- 32GB+ system RAM
- Sufficient storage for datasets and model checkpoints

### Software Requirements
```
Python >= 3.8
PyTorch >= 2.0.0
transformers >= 4.30.0
datasets >= 2.0.0
accelerate >= 0.20.0
peft >= 0.4.0
trl >= 0.4.0
wandb (for experiment tracking)
```

## 🚀 Installation

1. Clone the repository:
```bash
git clone https://github.com/xiong-wenjun/medical_GPT.git
cd medical_GPT
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up configuration:
```bash
cp config.example.yaml config.yaml
# Edit config.yaml with your settings
```

## 💻 Usage

### Pretraining

```bash
python pretrain.py \
    --model_name_or_path gpt2 \
    --dataset_path data/medical_corpus \
    --output_dir outputs/pretrain \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --learning_rate 5e-5
```

### Supervised Fine-Tuning

```bash
python sft.py \
    --model_name_or_path outputs/pretrain \
    --dataset_path data/medical_qa \
    --output_dir outputs/sft \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4
```

### Reinforcement Learning

```bash
python rl_training.py \
    --model_name_or_path outputs/sft \
    --reward_model_path outputs/reward_model \
    --output_dir outputs/rl \
    --num_train_epochs 1
```

### Inference

```bash
python inference.py \
    --model_path outputs/rl \
    --prompt "What are the symptoms of diabetes?"
```

## 📁 Project Structure

```
medical_GPT/
├── data/                      # Training datasets
│   ├── medical_corpus/        # Pretraining data
│   ├── medical_qa/            # SFT question-answer pairs
│   └── preference_data/       # RL preference data
├── models/                    # Model architectures
│   ├── pretrain_model.py
│   ├── sft_model.py
│   └── reward_model.py
├── training/                  # Training scripts
│   ├── pretrain.py
│   ├── sft.py
│   └── rl_training.py
├── utils/                     # Utility functions
│   ├── data_processing.py
│   ├── metrics.py
│   └── logging.py
├── configs/                   # Configuration files
│   ├── pretrain_config.yaml
│   ├── sft_config.yaml
│   └── rl_config.yaml
├── inference.py               # Inference script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🔧 Configuration

Key configuration parameters:

### Model Configuration
- `model_type`: Base model architecture (gpt2, llama, etc.)
- `hidden_size`: Model hidden dimension
- `num_layers`: Number of transformer layers
- `num_attention_heads`: Number of attention heads

### Training Configuration
- `learning_rate`: Learning rate for optimization
- `batch_size`: Training batch size
- `gradient_accumulation_steps`: Steps for gradient accumulation
- `max_length`: Maximum sequence length
- `warmup_steps`: Learning rate warmup steps

### RL Configuration
- `reward_model_type`: Type of reward model
- `ppo_epochs`: Number of PPO epochs
- `kl_coef`: KL divergence coefficient
- `value_loss_coef`: Value loss coefficient

## 📊 Evaluation

The model is evaluated on multiple dimensions:

1. **Medical Accuracy**: Correctness of medical information
2. **Helpfulness**: Usefulness of responses to users
3. **Safety**: Avoidance of harmful or misleading advice
4. **Coherence**: Logical flow and clarity of responses
5. **Empathy**: Appropriate emotional tone

### Metrics
- Perplexity (pretraining)
- BLEU/ROUGE scores (SFT)
- Reward scores (RL)
- Human evaluation ratings
- Medical accuracy benchmarks

## 🛡️ Safety Considerations

- Always include medical disclaimers
- Do not provide definitive diagnoses
- Recommend consulting healthcare professionals
- Avoid generating harmful medical advice
- Implement content filtering for sensitive topics
- Regular safety audits and red-teaming

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📚 Resources

### Research Papers
- "Attention Is All You Need" (Transformer architecture)
- "Language Models are Few-Shot Learners" (GPT-3)
- "Training language models to follow instructions with human feedback" (InstructGPT)
- "Constitutional AI: Harmlessness from AI Feedback" (Claude)

### Datasets
- PubMed Central (PMC)
- MIMIC-III/IV (Clinical data, requires credentialing)
- MedQA, MedMCQA (Medical question answering)
- HealthCareMagic, iCliniq (Medical conversations)

### Tools and Frameworks
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [DeepSpeed](https://www.deepspeed.ai/) - Distributed training
- [Weights & Biases](https://wandb.ai/) - Experiment tracking
- [TRL](https://github.com/huggingface/trl) - Transformer RL library

## ⚖️ License

This project is licensed under the Apache License 2.0 - see the LICENSE file for details.

## 📧 Contact

For questions, suggestions, or collaborations:
- Project Link: [https://github.com/xiong-wenjun/medical_GPT](https://github.com/xiong-wenjun/medical_GPT)
- Issues: [https://github.com/xiong-wenjun/medical_GPT/issues](https://github.com/xiong-wenjun/medical_GPT/issues)

## 🙏 Acknowledgments

- The open-source AI community
- Medical professionals providing domain expertise
- Researchers advancing LLM training methodologies
- Contributors and users of this project

---

**Disclaimer**: This is a research and educational project. The models developed should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of qualified health providers with questions regarding medical conditions.
