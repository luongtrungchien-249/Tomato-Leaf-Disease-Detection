# Nhận diện bệnh trên lá cà chua

## 1. Paper Research

Đề tài so sánh **ResNet-18**, **ResNet-18 + BiLSTM** và **DeiT-Tiny** trên ảnh lá cà chua. Thứ tự đọc đề xuất là **Mohanty → ReNet → ViT → DeiT**.

| Paper | Link | Áp dụng vào đề tài |
|---|---|---|
| **Using Deep Learning for Image-Based Plant Disease Detection — Mohanty et al. (2016)** | [arXiv:1604.03169](https://arxiv.org/abs/1604.03169) | Hiểu PlantVillage, cách xây dựng bài toán phân loại và lý do cần kiểm tra trên ảnh từ nguồn khác. |
| **Deep Residual Learning for Image Recognition — He et al. (2016)** | [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) | Giải thích backbone ResNet-18 trong mô hình đối chứng và nhánh CNN của mô hình kết hợp. |
| **ReNet: A Recurrent Neural Network Based Alternative to Convolutional Networks — Visin et al. (2015)** | [arXiv:1505.00393](https://arxiv.org/abs/1505.00393) | Tìm hiểu cách quét ảnh theo hàng và cột để dùng RNN trên dữ liệu không gian. Áp dụng ý tưởng này lên bản đồ đặc trưng của ResNet-18 để tạo chuỗi đầu vào cho BiLSTM. |
| **An Image Is Worth 16×16 Words — Dosovitskiy et al. (2021)** | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) | Tìm hiểu cách chia ảnh thành patch, tạo token, thêm thông tin vị trí và dùng self-attention để phân loại. |
| **Training Data-Efficient Image Transformers & Distillation Through Attention — Touvron et al. (2021)** | [arXiv:2012.12877](https://arxiv.org/abs/2012.12877) | Dùng DeiT-Tiny đã huấn luyện trên ImageNet-1K, thay đầu phân loại thành 10 lớp rồi fine-tune. [Checkpoint Hugging Face](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k). |
| **PlantDoc: A Dataset for Visual Plant Disease Detection — Singh et al. (2020)** | [arXiv:1911.10317](https://arxiv.org/abs/1911.10317) | Tham khảo dữ liệu ảnh thực vật thu từ nhiều nguồn để giải thích ảnh hưởng của nền và góc chụp. |

**Paper ứng dụng CNN + LSTM trên lá cà chua.** Chelladurai et al. (2025) dùng U-Net để phân đoạn, VGG-16 để trích đặc trưng và T-LSTM kết hợp attention để phân loại. Đọc **Hình 1 và mục 3.5.1** để liên hệ với thiết kế ResNet–BiLSTM. [Toàn văn trên Frontiers](https://doi.org/10.3389/fpls.2024.1467811).

## 2. Dataset

| Dataset | Quy mô | Cách dùng |
|---|---:|---|
| **PlantVillage Full — Hugging Face** | 54.304 ảnh RGB, 38 lớp cho toàn bộ cây trồng. Tập con cà chua có khoảng **18.160 ảnh, 10 lớp** theo bản kiểm kê RGB. | Bộ chính để huấn luyện, validation và test nội bộ. Lọc `host == "Tomato"` và dùng `class_label` làm nhãn. [Hugging Face](https://huggingface.co/datasets/fatemehENG/plantvillage-full) · [Bảng kiểm kê theo lớp](https://www.mdpi.com/2077-0472/16/16/1790). |
| **Tomato Leaf Disease Detection — Kaggle** | Khoảng **11.000 ảnh, 10 lớp**, chỉ gồm cà chua. Notebook tham chiếu ghi nhận 10.000 ảnh huấn luyện và 1.000 ảnh validation. | Dùng thử pipeline trên Kaggle. Nếu dùng cho thực nghiệm chính, kiểm tra ảnh trùng và dành một tập Test riêng. [Kaggle Dataset](https://www.kaggle.com/datasets/kaustubhb999/tomatoleaf) · [Notebook tham chiếu](https://www.kaggle.com/code/samanfatima7/tomato-leaf-disease-94-accuracy). |
| **New Plant Diseases Dataset — Kaggle** | Khoảng **87.000 ảnh RGB, 38 lớp** cho nhiều loại cây. Bộ ảnh đã qua augmentation ngoại tuyến. | Dùng khi muốn thử bộ lớn hơn. Với đề tài này, chỉ giữ các thư mục `Tomato___*`. Để đánh giá chính thức, ưu tiên chia ảnh gốc theo nhóm rồi tăng cường ảnh trên Train. [Kaggle Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset). |
| **Tomato Leaf Dataset V2 — Mendeley** | **731 ảnh gốc**, 7 lớp, trong đó 6 lớp chung với PlantVillage. | Dùng để kiểm tra ngoài vườn. Chọn thư mục `TomatoLeafMulticlass (Raw Data)` và chỉ lấy các ảnh thuộc 6 nhãn chung. [Mendeley Data](https://data.mendeley.com/datasets/bpfd9cns5g/2). |

### Lọc PlantVillage Tomato trên Google Colab

Đoạn mã tải bản RGB từ Hugging Face, lọc ảnh cà chua và đếm ảnh theo lớp trong từng split có sẵn.

```python
%pip install -q datasets

from collections import Counter
from datasets import load_dataset

plantvillage = load_dataset("fatemehENG/plantvillage-full")
tomato = plantvillage.filter(
    lambda host: host == "Tomato",
    input_columns=["host"],
)

for split_name, split in tomato.items():
    print(f"\n{split_name}: {len(split):,} ảnh")
    for label, count in sorted(Counter(split["class_label"]).items()):
        print(f"  {label}: {count:,}")
```

### Phương án áp dụng

1. **Dùng PlantVillage Tomato RGB làm bộ chính.** Kiểm tra ảnh trùng và nhóm ảnh cùng lá trước khi tạo bộ chia Train/Validation/Test dùng chung. Thẻ dữ liệu Hugging Face ghi nhận một số ID lá được tạo tự động, trong đó có vấn đề ghép metadata cho `Target_Spot`. [Thẻ dữ liệu](https://huggingface.co/datasets/fatemehENG/plantvillage-full).
2. **So sánh ResNet-18, ResNet-18 + BiLSTM và DeiT-Tiny** trên cùng 10 lớp bằng Macro-F1, Recall từng lớp và ma trận nhầm lẫn.
3. **Giữ Mendeley V2 để đánh giá cuối.** Sáu nhãn chung là Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Target Spot và Healthy. Đếm số ảnh thực tế sau khi lọc. Khi tính điểm, giữ đầu ra 10 lớp để các dự đoán rơi vào một lớp sai vẫn được tính là lỗi.
