from __future__ import annotations

import json
import os
import sys

INPUT_DIR = "data"
OUTPUT_DIR = "data_aug"
BOARD_SIZE = 12

# 变换类型后缀
TRANSFORMS = {
    "orig": {"flip_h": False, "flip_v": False},
    "hflip": {"flip_h": True, "flip_v": False},
    "vflip": {"flip_h": False, "flip_v": True},
    "rot180": {"flip_h": True, "flip_v": True},
}

def flip_board(board: list[list[int]], flip_h: bool, flip_v: bool) -> list[list[int]]:
    """对棋盘做水平/垂直翻转。"""
    result = board
    if flip_h:
        result = [row[::-1] for row in result]
    if flip_v:
        result = result[::-1]
    return result


def flip_direction_or_action(direction: str, flip_h: bool, flip_v: bool) -> str:
    """根据翻转轴映射方向或动作。水平翻转 LEFT<->RIGHT，垂直翻转 UP<->DOWN。"""
    result = direction
    if flip_h:
        result = {"LEFT": "RIGHT", "RIGHT": "LEFT", "UP": "UP", "DOWN": "DOWN"}[result]
    if flip_v:
        result = {"LEFT": "LEFT", "RIGHT": "RIGHT", "UP": "DOWN", "DOWN": "UP"}[result]
    return result


def augment_record(record: dict, flip_h: bool, flip_v: bool) -> dict:
    """对单条记录做变换：棋盘翻转 + 方向/动作映射。"""
    return {
        "tick": record["tick"],
        "board": flip_board(record["board"], flip_h, flip_v),
        "direction": flip_direction_or_action(record["direction"], flip_h, flip_v),
        "action": flip_direction_or_action(record["action"], flip_h, flip_v),
        "score": record.get("score", 0),
    }


def augment_file(input_path: str, output_dir: str, transform_name: str, flip_h: bool, flip_v: bool) -> int:
    """对单个 jsonl 文件做一种变换，输出到 output_dir。返回记录数。"""
    basename = os.path.basename(input_path)
    name_without_ext = os.path.splitext(basename)[0]
    output_filename = f"{name_without_ext}__{transform_name}.jsonl"
    output_path = os.path.join(output_dir, output_filename)

    count = 0
    with open(input_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            record = json.loads(line)
            augmented = augment_record(record, flip_h, flip_v)
            fout.write(json.dumps(augmented) + "\n")
            count += 1
    return count


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    jsonl_files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".jsonl"))
    if not jsonl_files:
        print(f"错误：{INPUT_DIR}/ 下没有 .jsonl 文件")
        sys.exit(1)

    print(f"原始数据: {INPUT_DIR}/ ({len(jsonl_files)} 个文件)")
    print(f"输出目录: {OUTPUT_DIR}/")
    print(f"变换种类: {list(TRANSFORMS.keys())}")
    print()

    total_count = 0
    for filename in jsonl_files:
        input_path = os.path.join(INPUT_DIR, filename)
        for transform_name, params in TRANSFORMS.items():
            count = augment_file(
                input_path, OUTPUT_DIR, transform_name,
                params["flip_h"], params["flip_v"],
            )
            total_count += count
        print(f"  {filename} -> 4 个增强文件")

    print(f"\n完成! 共生成 {len(jsonl_files) * 4} 个文件, {total_count} 条记录")
    print(f"训练时设置 DATA_DIR=\"{OUTPUT_DIR}\" 即可使用增强数据")


if __name__ == "__main__":
    main()
