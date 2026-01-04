import json
import sys
from pathlib import Path

def convert_to_ragcheck_format(input_path: str, output_path: str):
    """
    将自定义 JSON 格式转换为 RAGCheck 所需的格式。
    
    输入格式:
    [
      {
        "_id": "...",
        "question": "...",
        "gold_retrivel": "...",   # 注意：字段名是 retrivel（拼写错误？）
        "pred_retrivel": ["ctx1", "ctx2", ...]
      },
      ...
    ]
    
    输出格式:
    {
      "results": [
        {
          "query_id": "...",
          "query": "...",
          "gt_answer": "...",
          "response": "...",        # 若无 response 字段，则用 gold_retrivel 填充
          "retrieved_context": [{"doc_id": "...", "text": "..."}, ...]
        },
        ...
      ]
    }
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = []
    for idx, item in enumerate(data):
        query_id = item.get("_id", str(idx).zfill(3))
        query = item.get("question", "")
        gt_answer = item.get("gold_retrivel", "")  # 注意字段名是 gold_retrivel
        
        # 优先使用 response 字段（如果存在），否则用 gold_retrivel 作为占位
        response = item.get("response", gt_answer)
        
        pred_retrivel = item.get("pred_retrivel", [])
        if not isinstance(pred_retrivel, list):
            pred_retrivel = []

        retrieved_context = []
        for ctx_idx, text in enumerate(pred_retrivel):
            retrieved_context.append({
                "doc_id": f"doc_{idx}_{ctx_idx}",  # doc_id 按顺序生成，不重要
                "text": str(text) if text is not None else ""
            })

        results.append({
            "query_id": query_id,
            "query": query,
            "gt_answer": gt_answer,
            "response": response,
            "retrieved_context": retrieved_context
        })

    output_data = {"results": results}

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"✅ 转换完成！输出文件已保存至: {output_path}")


def main():
    if len(sys.argv) != 3:
        print("用法: python convert_ragcheck.py <input.json> <output.json>")
        print("示例: python convert_ragcheck.py input.json ragcheck_input.json")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    if not Path(input_file).exists():
        print(f"❌ 输入文件不存在: {input_file}")
        sys.exit(1)

    convert_to_ragcheck_format(input_file, output_file)


if __name__ == "__main__":
    main()