import os
import json
from datasets import load_dataset

print("TPanel-UI 데이터셋 다운로드 중...")
ds = load_dataset("chico-research/tpanel-ui", split="train")
print(f"총 {len(ds)} 샘플 로드됨")

os.makedirs("tpanel-ui/images", exist_ok=True)

annotations = []
for i, row in enumerate(ds):
    img = row["image"]
    if img.mode == "RGBA":
        img = img.convert("RGB")
    img_path = f"tpanel-ui/images/{i:04d}.jpg"
    img.save(img_path)

    annotations.append({
        "id": i,
        "img_filename": f"{i:04d}.jpg",
        "instruction": row.get("instruction", ""),
        "bbox": row.get("bbox", []),
        "data_type": row.get("data_type", "touch"),
        "platform": row.get("platform", ""),
    })

    if (i + 1) % 10 == 0:
        print(f"  {i+1}/{len(ds)} 완료")

with open("tpanel-ui/annotations.json", "w", encoding="utf-8") as f:
    json.dump(annotations, f, indent=2, ensure_ascii=False)

print(f"\n완료: tpanel-ui/images/ ({len(ds)}장), tpanel-ui/annotations.json")
print("샘플 확인:")
print(json.dumps(annotations[0], indent=2, ensure_ascii=False))
