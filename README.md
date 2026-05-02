# Tiny GPT

A lightweight, from-scratch implementation of a GPT language model featuring byte-pair encoding tokenization, rotary position embeddings, and multi-head attention mechanisms. Includes training, text generation, and interactive chat capabilities for learning and experimentation.

## Features

- **Custom Tokenizer**: Byte-pair encoding (BPE) implementation with multiple optimization variants
  - Standard BPE tokenizer
  - Optimized faster BPE variant
  - Ultra-fast BPE implementation
- **Transformer Architecture**:
  - Multi-head self-attention mechanism
  - Rotary Position Embeddings (RoPE) for improved positional encoding
  - Transformer blocks with feed-forward networks
  - Token and position embeddings

- **Training & Optimization**:
  - End-to-end model training pipeline
  - Support for custom datasets
  - Model checkpointing and artifact storage
- **Text Generation**:
  - Batch text generation with configurable parameters
  - Temperature-based sampling for controlled randomness
- **Interactive Chat Interface**:
  - Real-time chat with trained model
  - Conversational AI capabilities
- **Configuration Management**:
  - Centralized configuration for model hyperparameters
  - Easy model and tokenizer customization

## Project Structure

```
.
├── chat.py                 # Interactive chat interface
├── train.py               # Model training script
├── generate.py            # Text generation script
├── config.py              # Configuration settings
├── input.txt              # Input data
│
├── model/
│   ├── gpt.py            # Main GPT model
│   ├── block.py          # Transformer blocks
│   ├── attention.py      # Multi-head attention
│   ├── embeddings.py     # Token/position embeddings
│   └── rope.py           # Rotary position embeddings
│
├── tokenizer/
│   ├── bpe.py            # Core BPE tokenizer
│   ├── utils.py          # Tokenizer utilities
│   └── variants/
│       ├── bpe_faster.py      # Optimized BPE
│       ├── bpe_fastest.py     # Ultra-fast BPE
│       └── byte_pair.py       # Byte-pair implementation
│
├── data/
│   └── dataset.py        # Dataset utilities
│
└── artifacts/
    ├── model.pt          # Trained model weights
    └── tokenizer.json    # Tokenizer vocabulary
```

## Quick Start

1. **Train the model**:

   ```bash
   python train.py
   ```

2. **Generate text**:

   ```bash
   python generate.py
   ```

3. **Chat with the model**:
   ```bash
   python chat.py
   ```

## Configuration

Edit `config.py` to customize:

- Model dimensions and layer count
- Training hyperparameters
- Tokenizer settings
- Generation parameters

## Requirements

See your project dependencies for Python version and required packages.

## License

MIT
