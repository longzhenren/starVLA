import os
import json
import math
import glob
import argparse
from tqdm import tqdm

def transform_6d(vec):
    """
    输入: [x, y, z, roll, yaw, pitch] (单位: 厘米, 角度为度)
    输出: [x, y, z, roll, pitch, yaw] (单位: 米, 角度为弧度)
    """
    if not vec or len(vec) < 6:
        return [0.0] * 6

    # 1. 坐标缩放 (cm -> m) 与 Y 轴取反
    x = vec[0] * 0.01
    y = -vec[1] * 0.01
    z = vec[2] * 0.01
    
    # 2. 提取角度 (注意输入顺序是 Roll, Yaw, Pitch)
    roll_deg = vec[3]
    yaw_deg = vec[4]
    pitch_deg = vec[5]
    
    # 3. Yaw + 180 度，并映射回 [-180, 180] 区间
    yaw_deg = (yaw_deg + 180.0)
    yaw_deg = (yaw_deg + 180.0) % 360.0 - 180.0
    
    # 4. 转换为弧度 (Radians)
    roll_rad = math.radians(roll_deg)
    pitch_rad = math.radians(pitch_deg)
    yaw_rad = math.radians(yaw_deg)
    
    # 5. 输出严格顺序: [x, y, z, Roll, Pitch, Yaw]
    return [x, y, z, roll_rad, pitch_rad, yaw_rad]

def main():
    parser = argparse.ArgumentParser(description="转换旧版 Eval JSON 到新版格式 (m, 弧度, RPY)")
    parser.add_argument('--src-dir', type=str, required=True, help="原始 eval_json_data 目录")
    parser.add_argument('--dst-dir', type=str, required=True, help="转换后存放的新目录")
    args = parser.parse_args()

    os.makedirs(args.dst_dir, exist_ok=True)
    files = glob.glob(os.path.join(args.src_dir, "*.json"))
    files = [f for f in files if not f.endswith("_local.json")]

    print(f"🔍 找到 {len(files)} 个待转换的评估 JSON 文件...")

    success_count = 0
    for fpath in tqdm(files, desc="Converting"):
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 组装新结构
            new_data = {
                "instruction": data.get("instruction", ""),
                "instruction_unified": data.get("instruction_unified", ""),
                "use_obj": data.get("use_obj", 0),
                "obj_id": data.get("obj_id", 0),
                "initial_pos": transform_6d(data.get("initial_pos", [0]*6)),
                "end_pos": transform_6d(data.get("end_pos", [0]*6)),
                "target_pos": transform_6d(data.get("target_pos", [0]*6)),
                "reference": {
                    # 使用 raw 路径进行转换
                    "trajectory": [transform_6d(pt) for pt in data.get("reference_path_raw", [])]
                }
            }

            out_path = os.path.join(args.dst_dir, os.path.basename(fpath))
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(new_data, f, indent=2)
                
            success_count += 1
        except Exception as e:
            print(f"\n❌ 处理 {fpath} 失败: {e}")

    print(f"\n✅ 转换完成！成功: {success_count}/{len(files)}")
    print(f"📁 新数据已保存至: {args.dst_dir}")

if __name__ == '__main__':
    main()