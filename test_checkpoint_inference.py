#!/usr/bin/env python3
"""Test checkpoint loading and inference."""
import os, sys, torch
from pathlib import Path
from omegaconf import OmegaConf
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

def test_checkpoint(ckpt_path, config_path):
    print(f"=== Testing Checkpoint ===")
    print(f"Checkpoint: {ckpt_path}")
    
    # Load config
    cfg = OmegaConf.load(config_path)
    
    # Determine framework
    framework_cfg = cfg.get('framework', {})
    framework_name = framework_cfg.get('name', 'QwenGR00T')
    
    print(f"Building model: {framework_name}")
    
    # Import and build model
    if 'GR00T' in framework_name or 'groot' in framework_name.lower():
        from starVLA.model.framework.QwenGR00T import Qwen_GR00T
        model = Qwen_GR00T(cfg)
    elif 'OFT' in framework_name or 'oft' in framework_name.lower():
        from starVLA.model.framework.QwenOFT import Qwenvl_OFT
        model = Qwenvl_OFT(cfg)
    else:
        print(f"Unknown framework: {framework_name}")
        return False
    
    # Load LoRA adapter
    lora_path = os.path.join(ckpt_path, "lora_adapter")
    if os.path.exists(lora_path):
        from peft import PeftModel
        # QwenGR00T uses qwen_vl_interface.model as the VLM
        if hasattr(model, 'qwen_vl_interface'):
            model.qwen_vl_interface.model = PeftModel.from_pretrained(model.qwen_vl_interface.model, lora_path)
            model.qwen_vl_interface.model = model.qwen_vl_interface.model.merge_and_unload()
            print("✓ LoRA loaded")
    
    # Load trainable weights
    weights_path = os.path.join(ckpt_path, "trainable_weights.pt")
    if os.path.exists(weights_path):
        state = torch.load(weights_path, map_location='cpu')
        if 'action_model' in state:
            model.action_model.load_state_dict(state['action_model'])
            print("✓ action_model loaded")
    
    model.eval()
    model = model.to('cuda')
    
    # Create dummy batch
    output_mode = cfg.loss.get("output_mode", "PVA")
    action_dim = 12 if output_mode == "PWVA" else (6 if output_mode == "PW" else 9)
    horizon = cfg.data.get("horizon", 16)
    history_window = cfg.model.get("history_window", 4)
    
    dummy_img = Image.new('RGB', (224, 224), color=(128, 128, 128))
    batch = {
        'image': [[dummy_img], [dummy_img]],
        'lang': ["Move forward", "Turn left"],
        'state': torch.randn(2, 1, action_dim).cuda(),
        'history_actions': torch.randn(2, history_window, action_dim).cuda(),
        'action': torch.randn(2, horizon, action_dim).cuda(),
        'action_mask': torch.ones(2, horizon).cuda(),
    }
    
    # Test inference
    print("\nTesting inference...")
    with torch.no_grad():
        output = model.forward(batch)
        print(f"✓ Inference successful")
        if isinstance(output, dict):
            print(f"Output keys: {list(output.keys())}")
            for k, v in output.items():
                if isinstance(v, torch.Tensor):
                    print(f"  {k}: {v.shape}")
        print("\n✓ CHECKPOINT TEST PASSED")
        return True
    
if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "/root/shared-nvme/zhangzhibo/vla_ckpt/exp005/exp005_qwen3-2b_nodepth_gr00t_pwva_20260221_022746/checkpoints/step_44000"
    config = sys.argv[2] if len(sys.argv) > 2 else "starVLA/config/training/experiment_matrix_2026/exp005.yaml"
    try:
        test_checkpoint(ckpt, config)
    except Exception as e:
        print(f"\n✗ CHECKPOINT TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
