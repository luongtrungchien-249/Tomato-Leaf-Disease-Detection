# Dữ liệu nhận diện bệnh trên lá cà chua

Hai nguồn dùng cùng định dạng **JPEG RGB 256×256**. Ảnh ngoài vườn được giữ tỉ lệ khi đổi kích thước, có đệm nền xám khi cần. Các ảnh cùng nguồn và nhãn nằm dưới `images/<source>/<label>/`. Dùng **`manifest.csv`** để lọc tập và đọc đường dẫn ảnh. Thư mục ảnh có cả các mẫu được lưu để đối chiếu và đánh dấu `excluded`.

| Tệp | Nội dung |
|---|---|
| `tomato-leaf-datasets.zip` | Gói ảnh chuẩn hóa từ hai nguồn, có manifest, bảng đối chiếu và tài liệu này |
| `manifest.csv` | Một dòng mỗi ảnh, gồm đường dẫn tương đối, nguồn, nhãn, `class_id`, split, nhóm và lý do loại |
| `audit.json` | Bảng mã 10 lớp, số ảnh thực tế theo nguồn, split và lớp, số liên kết trùng và lý do loại |
| `duplicate_pairs.csv` | Liên kết ảnh trùng byte, trùng pixel, gần trùng hoặc có cùng tên ảnh nguồn trong Mendeley |
| `prepare.py` | Mã chuẩn hóa, rà trùng, tạo split và ghi manifest |

## Số lượng ảnh sau xử lý

| Nguồn | Tổng | Train | Validation | Test nội bộ | Test ngoài vườn | Loại khỏi đánh giá |
|---|---:|---:|---:|---:|---:|---:|
| PlantVillage Tomato | 18.160 | 12.705 | 2.729 | 2.726 | 0 | 0 |
| Mendeley V2 | 731 | 0 | 0 | 0 | 115 | 616 |

Test ngoài vườn gồm 1 Bacterial Spot, 2 Early Blight, 71 Healthy, 12 Late Blight, 25 Leaf Mold và 4 Target Spot. Recall của các lớp chỉ có một vài mẫu có thể thay đổi mạnh chỉ vì một dự đoán.

## PlantVillage

- Dùng 18.160 ảnh thuộc 10 lớp cà chua từ bản Hugging Face tại revision `9dd0c997634042d0d676a306c0bf88eca2bd534b`. Cột `source_split` lưu phân chia gốc và cột `split` lưu phân chia thực nghiệm.
- Chia theo lớp và theo nhóm ảnh với seed 42, hướng tới tỉ lệ 70/15/15. Nhóm gồm liên kết trùng, ID lá đáng tin từ nguồn và mã lá hiện rõ trong tên ảnh. Một nhóm nội bộ chỉ thuộc một split. Nhóm có nhãn PlantVillage mâu thuẫn được loại khỏi các split thực nghiệm.
- Cả 1.404 ID lá do nguồn cung cấp cho Target Spot được đánh dấu `leaf_id_trusted=False`. Tên ảnh lớp này chỉ có mã ảnh. Các cặp trùng được nối thành nhóm trước khi chia. Danh tính lá vật lý của những ảnh còn lại có thể chưa xác định được.

## Mendeley V2

- Chuẩn hóa toàn bộ 731 tệp JPEG trong thư mục Raw Data. Nhiều ảnh có chung phần tên trước hậu tố Roboflow `.rf.`. Ảnh đại diện phải khớp SHA-256 với một ảnh đã chú thích cùng tên gốc. Lớp được tổng hợp từ các tệp YOLO của cùng ảnh gốc. Ảnh gốc nhiều lớp, ảnh thiếu chú thích, biến thể, Black Spot và ảnh trùng với PlantVillage được loại khỏi `external_test`.
- Khi chấm `external_test`, giữ đầu ra 10 lớp. Macro-F1 ngoài vườn nên lấy trung bình trên các lớp có nhãn thật trong tập. Dự đoán sang lớp khác vẫn tính là lỗi.
- Mã lớp YOLO được đối chiếu với triển khai dùng trực tiếp Mendeley V2. Tệp ZIP nguồn không kèm `data.yaml`. [Mã tham chiếu](https://github.com/sriram-mahendran/fyp-tomato_leaf_disease_localization_detection/blob/main/vis.py#L10-L18)

## Kiểm tra trùng

Pipeline so sánh SHA-256 của byte nguồn và của pixel RGB giải mã. Ảnh gần trùng được sàng bằng pHash 64 bit với khoảng cách Hamming tối đa 4, sau đó xác nhận bằng SSIM xám từ 0,95 trên ảnh thu nhỏ 64×64. Cách này rà các ảnh có bố cục tương đồng. Các ảnh thay đổi nhiều về góc, crop hoặc nền có thể không vượt ngưỡng.

## Nguồn và giấy phép

- PlantVillage do Sharada P. Mohanty, David P. Hughes và Marcel Salathé công bố, bản đóng gói Hugging Face theo CC0 1.0. [PlantVillage Full](https://huggingface.co/datasets/fatemehENG/plantvillage-full)
- Tomato Leaf Dataset V2 do Ahmed Imtiaz, Fahad Bin Islam Swapnil, Syed Rayhan Masud và Debajoyti Karmaker công bố theo CC BY 4.0. Bản này chuyển kích thước, chuẩn lại nhãn, chọn ảnh đại diện và gán split mới. [Dataset gốc](https://doi.org/10.17632/bpfd9cns5g.2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Tạo lại manifest và ảnh

Chạy từ thư mục gốc dự án bằng Python 3.11. Mã dùng ZIP Mendeley V2 tại `Data/.cache/mendeley-v2.zip` và shard thứ hai của PlantVillage tại `Data/.cache/train-00001-of-00002.parquet`. Bản tải theo nhóm Parquet có thể dùng dưới tên `Data/.cache/plantvillage-tomato.parquet`.

```powershell
python -m pip install -r Data/requirements.txt
python Data/prepare.py
```
