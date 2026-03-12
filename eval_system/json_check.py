import os
import json
import glob
import argparse
from collections import Counter

def main():
    parser = argparse.ArgumentParser(description="检查评估 JSON 数据结构和包含的键")
    parser.add_argument('--eval-data', type=str, required=True, help="评估 JSON 所在的目录 (如 ./eval_json_data)")
    args = parser.parse_args()

    files = glob.glob(os.path.join(args.eval_data, "*.json"))
    # 排除我们之前可能生成的本地记录文件
    files = [f for f in files if not f.endswith("_local.json")]
    
    if not files:
        print(f"⚠️ 在 {args.eval_data} 中没有找到 JSON 文件！")
        return

    print(f"🔍 开始扫描 {len(files)} 个评估 JSON 文件...\n")

    stats = {
        'is_list': 0,
        'is_dict': 0,
        'has_use_obj': 0,
        'has_target_pos': 0
    }

    # 统计不同结构中出现的 Keys
    list_element_keys = Counter()
    dict_root_keys = Counter()
    
    # 记录哪些文件没有找到目标信息，方便抽查
    missing_obj_info_files = []

    for f in files:
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
        except Exception as e:
            print(f"❌ 读取 {f} 失败: {e}")
            continue

        has_obj = False
        has_pos = False

        if isinstance(data, list):
            stats['is_list'] += 1
            if len(data) > 0:
                frame0 = data[0]
                for k in frame0.keys():
                    list_element_keys[k] += 1
                
                # 检查第一帧是否带有物体信息
                if 'use_obj' in frame0: has_obj = True
                if 'target_pos' in frame0 or 'target_position' in frame0: has_pos = True
                
                # 有些时候可能保存在特定的如 "environment" 或 "meta" 字段里，这里也会被打印出来
                
        elif isinstance(data, dict):
            stats['is_dict'] += 1
            for k in data.keys():
                dict_root_keys[k] += 1
                
            if 'use_obj' in data: has_obj = True
            if 'target_pos' in data or 'target_position' in data: has_pos = True

        if has_obj: stats['has_use_obj'] += 1
        if has_pos: stats['has_target_pos'] += 1
        
        if not has_pos:
            missing_obj_info_files.append(os.path.basename(f))

    # ================= 打印报告 =================
    print("=" * 50)
    print("📊 评估数据结构扫描报告")
    print("=" * 50)
    print(f"顶层为 List 的文件数: {stats['is_list']}")
    print(f"顶层为 Dict 的文件数: {stats['is_dict']}")
    print(f"包含 use_obj 字段数:  {stats['has_use_obj']}")
    print(f"包含 target_pos 字段数: {stats['has_target_pos']}")
    print("-" * 50)

    if stats['is_list'] > 0:
        print("💡 [List 结构] 第 0 帧中包含的 Keys 及其出现次数:")
        for k, v in list_element_keys.most_common():
            print(f"  - '{k}': {v} 次")

    if stats['is_dict'] > 0:
        print("\n💡 [Dict 结构] 顶层包含的 Keys 及其出现次数:")
        for k, v in dict_root_keys.most_common():
            print(f"  - '{k}': {v} 次")

    print("=" * 50)
    if missing_obj_info_files:
        print(f"\n⚠️ 提示: 共有 {len(missing_obj_info_files)} 个文件没有找到明确的 target_pos 字段。")
        print("前 5 个缺少物体位置的文件示例:")
        for f in missing_obj_info_files[:5]:
            print(f"  - {f}")

if __name__ == '__main__':
    main()