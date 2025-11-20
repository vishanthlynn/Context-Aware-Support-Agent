# Context-Aware Support Agent

**LLM-Based Dialogue Summarization Engine**

## 🎯 Project Overview

This project implements a context-aware customer support agent that automates dialogue summarization using fine-tuned Large Language Models. The system reduces support agent handling time by generating accurate, empathetic summaries of customer service conversations.

## 🚀 Key Features

- **Fine-tuned Llama-2-7b-chat** on customer support dialogue data
- **QLoRA (Quantized Low-Rank Adaptation)** for efficient training on constrained hardware
- **4-bit Quantization** to reduce memory footprint by 75%
- **Zero-shot baseline outperformance** by 12% on ROUGE-L metric
- **Empathetic tone enforcement** through carefully designed system prompts

## 📊 Results

- **ROUGE-L Score**: 0.42
- **Performance Retention**: 98% of full-precision (FP16) performance
- **Baseline Improvement**: 12% improvement over zero-shot Flan-T5
- **Hardware**: Optimized for T4 GPU (16GB VRAM)

## 🛠️ Technology Stack

- **Base Model**: Llama-2-7b-chat (Meta)
- **Fine-tuning Method**: QLoRA (4-bit quantization + LoRA adapters)
- **Framework**: PyTorch, Hugging Face Transformers
- **Dataset**: DialogSum (customer-agent dialogues)
- **Libraries**: bitsandbytes, PEFT, Accelerate

## 💡 Why QLoRA?

Full fine-tuning of a 7B parameter model requires over 100GB of VRAM. QLoRA enables efficient training on consumer-grade GPUs by:

1. **4-bit Quantization**: Compresses model weights from 32-bit floats to 4-bit integers
2. **LoRA Adapters**: Only trains small adapter layers (~1% of parameters)
3. **Frozen Base Model**: Keeps the pre-trained weights intact

This approach achieves 98% of full fine-tuning performance while using only ~16GB VRAM (T4 GPU).

## 📁 Repository Structure

```
Context-Aware-Support-Agent/
├── README.md                          # This file
├── training_logs.ipynb                # Jupyter notebook with training logs
└── requirements.txt                   # Python dependencies
```

## 🔧 Setup & Installation

```bash
# Clone the repository
git clone https://github.com/vishanthlynn/Context-Aware-Support-Agent.git
cd Context-Aware-Support-Agent

# Install dependencies
pip install -r requirements.txt

# Run the training notebook
jupyter notebook training_logs.ipynb
```

## 📈 Training Details

- **Epochs**: 3
- **Learning Rate**: 2e-4
- **Batch Size**: 4 (with gradient accumulation)
- **LoRA Rank**: 16
- **LoRA Alpha**: 32
- **Target Modules**: q_proj, v_proj, k_proj, o_proj

## 🎓 Key Concepts

### QLoRA (Quantized Low-Rank Adaptation)
A parameter-efficient fine-tuning technique that combines quantization and LoRA to enable training large models on consumer hardware.

### ROUGE-L
A metric for evaluating summarization quality by measuring the longest common subsequence between generated and reference summaries.

### DialogSum
A dataset containing ~13K customer service dialogue pairs, perfect for training dialogue summarization models.

## 📝 Usage Example

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Load base model
base_model = "meta-llama/Llama-2-7b-chat-hf"
tokenizer = AutoTokenizer.from_pretrained(base_model)

# Load fine-tuned adapter
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    load_in_4bit=True,
    device_map="auto"
)
model = PeftModel.from_pretrained(model, "path/to/adapter")

# Generate summary
dialogue = "Customer: My order hasn't arrived...\nAgent: Let me check..."
inputs = tokenizer(dialogue, return_tensors="pt")
summary = model.generate(**inputs, max_length=150)
```

## 🔬 Evaluation Metrics

- **ROUGE-1**: Measures unigram overlap
- **ROUGE-2**: Measures bigram overlap  
- **ROUGE-L**: Measures longest common subsequence (primary metric)

## 📚 References

- [Llama 2 Paper](https://arxiv.org/abs/2307.09288)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [DialogSum Dataset](https://github.com/cylnlp/dialogsum)

## 👤 Author

**Vishanth Dandu**  
AI/ML Engineer | LLM Fine-Tuning · GNNs · Fraud Detection · Low-Latency Systems

- 📧 Email: vishanthlynn60@gmail.com
- 🔗 GitHub: [github.com/vishanthlynn](https://github.com/vishanthlynn)
- 💼 LinkedIn: [linkedin.com/in/vishanth-dandu](https://linkedin.com/in/vishanth-dandu)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Built with ❤️ for efficient, production-ready AI systems**

