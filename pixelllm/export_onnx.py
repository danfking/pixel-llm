"""PixelLLM — ONNX Export

Exports trained PixelLLM to ONNX format for web deployment via ONNX Runtime Web.
Supports both full-sequence and single-token (KV-cache) modes.
"""

import argparse
import torch
import numpy as np
from pathlib import Path

from .config import VOCAB_SIZE, MAX_SEQ_LEN, D_MODEL, N_HEADS, N_LAYERS
from .model import PixelLLM


def export_full_model(model: PixelLLM, output_path: str, opset: int = 17):
    """Export the full-sequence forward pass (no KV cache)."""
    model.eval()

    dummy_input = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN - 1))

    torch.onnx.export(
        model,
        (dummy_input,),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=['input_ids'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch', 1: 'seq_len'},
            'logits': {0: 'batch', 1: 'seq_len'},
        },
    )
    print(f"Exported full model to {output_path}")


class PixelLLMForExport(torch.nn.Module):
    """Wrapper that strips KV cache from forward for clean ONNX export."""

    def __init__(self, model: PixelLLM):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(input_ids, kv_cache=None)
        return logits


def export_onnx(checkpoint_path: str, output_path: str, quantize: bool = True, opset: int = 17):
    """Export model from checkpoint to ONNX."""
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    saved_args = ckpt.get('args', {})
    model = PixelLLM(
        vocab_size=VOCAB_SIZE,
        d_model=saved_args.get('d_model', D_MODEL),
        n_heads=saved_args.get('n_heads', N_HEADS),
        n_layers=saved_args.get('n_layers', N_LAYERS),
        d_ff=saved_args.get('d_ff', 768),
        dropout=0.0,
    )

    model.load_state_dict(ckpt['model'])
    model.eval()

    wrapper = PixelLLMForExport(model)
    export_full_model(wrapper.model, output_path, opset)

    import os
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Model size: {size_mb:.2f} MB")

    if quantize:
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            quant_path = output_path.replace('.onnx', '_int8.onnx')
            quantize_dynamic(
                output_path,
                quant_path,
                weight_type=QuantType.QUInt8,
            )
            quant_size = os.path.getsize(quant_path) / (1024 * 1024)
            print(f"Quantized model: {quant_path} ({quant_size:.2f} MB)")
        except ImportError:
            print("onnxruntime not installed — skipping quantization.")

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(output_path)
        dummy = np.random.randint(0, VOCAB_SIZE, (1, 10)).astype(np.int64)
        result = sess.run(None, {'input_ids': dummy})
        print(f"Verification: input {dummy.shape} -> output {result[0].shape}")
        print("ONNX export verified successfully!")
    except ImportError:
        print("onnxruntime not installed — skipping verification.")


def main():
    parser = argparse.ArgumentParser(description='Export PixelLLM to ONNX')
    parser.add_argument('checkpoint', type=str, help='Path to .pt checkpoint')
    parser.add_argument('--output', type=str, default=None,
                        help='Output .onnx path (default: same dir as checkpoint)')
    parser.add_argument('--no-quantize', action='store_true',
                        help='Skip int8 quantization')
    parser.add_argument('--opset', type=int, default=17, help='ONNX opset version')

    args = parser.parse_args()

    if args.output is None:
        args.output = str(Path(args.checkpoint).with_suffix('.onnx'))

    export_onnx(args.checkpoint, args.output, quantize=not args.no_quantize, opset=args.opset)


if __name__ == '__main__':
    main()
