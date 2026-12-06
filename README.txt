# Vietnam Stock News Analyzer

## Mục tiêu
Chọn một mã cổ phiếu Việt Nam (HOSE/HNX/UPCoM), thu thập tin liên quan và phân loại tin theo:
- Micro: tin trực tiếp về doanh nghiệp/mã cổ phiếu.
- Industry: tin ngành (nếu người dùng nhập ngành).
- Macro: tin vĩ mô Việt Nam.

## Mô hình ngôn ngữ
- Tiêu đề tiếng Anh: ProsusAI/finbert (FinBERT), có thể dùng Hugging Face Inference API hoặc chạy local.
- Tiêu đề tiếng Việt: FiinGroup/phobert-finetuned chạy local. Model card mô tả đây là PhoBERT fine-tuned trên khoảng 15.000 tin tài chính tiếng Việt giai đoạn 2020-2024; hiệu năng công bố là do tác giả cung cấp và cần được kiểm chứng độc lập.
- PhoBERT tiếng Việt không gọi bằng Hugging Face API trong bản này; lựa chọn API chỉ áp dụng cho tin tiếng Anh.

Lưu ý quan trọng: pipeline phân tích tiêu đề RSS, không tải và phân tích toàn văn bài báo. Kết quả sentiment là tín hiệu tâm lý tin tức, không phải dự báo giá hay khuyến nghị mua/bán. Cần đánh giá chất lượng trên tập dữ liệu có nhãn trước khi dùng cho nghiên cứu định lượng.

## Cài đặt trên Windows PowerShell
Mở PowerShell tại thư mục `FinBERT_Vietnam_Stock_Demo` rồi chạy:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Không cần chạy `Activate.ps1`, vì vậy tránh được lỗi PowerShell chặn script.

## Cách sử dụng
1. Nhập mã cổ phiếu, ví dụ FPT, VCB, CTG, MBB, HPG.
2. Nên nhập tên doanh nghiệp để giảm nhầm lẫn mã cổ phiếu.
3. Có thể nhập ngành để thu thập thêm tin ngành.
4. Chọn khoảng ngày và nhóm tin.
5. Chọn Local hoặc Hugging Face API. API chỉ phân tích tin tiếng Anh; tin tiếng Việt dùng PhoBERT local.
6. Xem tab bài báo để kiểm tra tiêu đề, nguồn, ngày đăng, ngôn ngữ và đường dẫn gốc.
7. Tải kết quả CSV.

## Nguồn và giới hạn
- Thu thập qua Google News RSS (truy vấn tiếng Việt và tiếng Anh).
- RSS có thể trả về số lượng kết quả giới hạn; bộ lọc ngày không đảm bảo dữ liệu đầy đủ.
- Tin Micro chỉ giữ các tiêu đề có chứa mã cổ phiếu hoặc tên doanh nghiệp nhập vào. Tin ngành/vĩ mô là tin bối cảnh, không nhất thiết đề cập trực tiếp đến doanh nghiệp.
- Tin trùng lặp được loại bỏ dựa trên độ tương đồng tiêu đề; các sự kiện có thể vẫn bị trùng hoặc bị loại nhầm.
- Cần cập nhật tên công ty/ngành khi đổi mã cổ phiếu.


## Biểu đồ giá cổ phiếu
- Chọn khoảng thời gian biểu đồ ở thanh bên: 1, 3, 6 tháng; 1, 2 hoặc 5 năm.
- Biểu đồ hiển thị giá đóng cửa, MA20, MA50 và khối lượng giao dịch.
- Dữ liệu lấy từ Yahoo Finance thông qua thư viện yfinance.
- Ứng dụng thử các hậu tố .VN, .HN và .UP. Mức độ bao phủ mã Việt Nam không đồng đều;
  nếu không tìm thấy dữ liệu, thử kiểm tra mã trên Yahoo Finance.
- Dữ liệu giá có thể chậm/thiếu và không thay thế dữ liệu chính thức từ sở giao dịch.


BIỂU ĐỒ GIÁ CỔ PHIẾU
- Ứng dụng có khu vực biểu đồ giá riêng, độc lập với bước thu thập/phân tích tin tức.
- Nhập mã cổ phiếu, chọn khoảng thời gian từ 1 tháng đến 5 năm.
- Biểu đồ hiển thị giá đóng cửa, MA20, MA50 và khối lượng giao dịch nếu Yahoo Finance có dữ liệu.
- Ứng dụng thử lần lượt các mã Yahoo Finance dạng .VN, .HN và .UP. Không phải mọi mã cổ phiếu Việt Nam đều có dữ liệu trên Yahoo Finance.
- Dữ liệu giá cần kết nối Internet và có thể thiếu/chậm cập nhật; không dùng thay dữ liệu giao dịch chính thức.
