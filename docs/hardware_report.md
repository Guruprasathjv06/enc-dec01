# TranslitAI Local Hardware & Training Configuration Report

## Detected Local Hardware

- **Operating System**: `Windows-11-10.0.26300-SP0`
- **Python Version**: `3.12.10`
- **CPU Model**: `Intel64 Family 6 Model 189 Stepping 1, GenuineIntel`
- **CPU Logical Cores**: `8`
- **Total RAM**: `15.66 GB`
- **Available RAM (at detection)**: `1.85 GB`
- **Available Disk Space**: `310.75 GB`
- **PyTorch Version**: `2.15.0+cpu`
- **NVIDIA CUDA Available**: `False`
- **GPU Model**: `None (CPU-only)`
- **GPU Memory**: `0.0 GB`
- **Selected Compute Device**: `cpu`

## Automatically Selected Training Configuration

```json
{
  "d_model": 128,
  "num_heads": 4,
  "num_encoder_layers": 3,
  "num_decoder_layers": 3,
  "d_ff": 512,
  "dropout": 0.05,
  "max_seq_len": 64,
  "batch_size": 128,
  "learning_rate": 0.001,
  "weight_decay": 0.0001,
  "grad_clip": 1.0,
  "epochs": 14,
  "early_stopping_patience": 5,
  "use_amp": false,
  "num_workers": 0,
  "pin_memory": false,
  "temperature": 0.5,
  "max_train_per_lang": 2000,
  "max_val_per_lang": 300,
  "max_test_per_lang": 300,
  "device": "cpu",
  "seed": 42
}
```

## Computational Requirement Estimate & Limitations

- **CPU-Only Execution**: No NVIDIA CUDA GPU is present (`torch.cuda.is_available() == False`).
- **Model Sizing**: A `d_model=128`, `num_heads=4`, `3+3` layer Transformer has ~1.3M–1.5M parameters (~6 MB float32 weights), which fits comfortably in CPU L3 cache and RAM.
- **Dataset & Epoch Budget**: Because CPU throughput is significantly lower than GPU throughput and available RAM is constrained, training uses `num_workers=0`, `batch_size=128` and caps per-language training samples to `2000` balanced across languages with temperature sampling (`T=0.5`).
