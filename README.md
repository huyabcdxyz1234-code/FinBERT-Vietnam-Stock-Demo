\# Vietnam Stock News Sentiment Analyzer

\### Phân tích tâm lý tin tức cổ phiếu Việt Nam bằng FinBERT và PhoBERT



\## 1. Giới thiệu dự án



Vietnam Stock News Sentiment Analyzer là ứng dụng phân tích tâm lý tin tức liên quan đến thị trường chứng khoán Việt Nam.



Ứng dụng cho phép người dùng lựa chọn mã cổ phiếu, khoảng thời gian tìm kiếm và phạm vi tin tức. Hệ thống thu thập dữ liệu từ Google News RSS, phân loại tin theo mức độ liên quan, loại bỏ bài viết trùng lặp và sử dụng các mô hình ngôn ngữ tài chính để phân tích sắc thái cảm xúc.



Mục tiêu là cung cấp một công cụ hỗ trợ theo dõi tâm lý tin tức đối với doanh nghiệp và cổ phiếu, đồng thời tổng hợp kết quả thành các chỉ số định lượng và thống kê theo thời gian.



\*\*Công nghệ chính:\*\*

\- Python

\- Streamlit

\- FinBERT

\- PhoBERT tài chính

\- Hugging Face Inference API

\- Google News RSS

\- Pandas và Altair



\## 2. Chức năng chính



\### 2.1. Thu thập tin tức



Người dùng có thể:

\- Nhập mã cổ phiếu cần phân tích, ví dụ: FPT, VCB, CTG, MBB, HPG, TCB, VPB, LPB, FRT, NCT và CMG.

\- Lựa chọn ngày bắt đầu và ngày kết thúc.

\- Chọn phạm vi tin cần thu thập.

\- Thiết lập số lượng bài báo tối đa đưa vào phân tích.



Nguồn dữ liệu được thu thập thông qua Google News RSS với truy vấn tiếng Việt và tiếng Anh.



Đối với khoảng thời gian dài, hệ thống chia truy vấn thành từng tháng để thực hiện thu thập dữ liệu theo từng giai đoạn.



\### 2.2. Phân loại tin tức



Tin tức được chia thành bốn nhóm:



| Nhóm | Nội dung |

|---|---|

| Company | Hoạt động kinh doanh, doanh thu, lợi nhuận, hợp đồng, dự án và các thông tin trực tiếp về doanh nghiệp. |

| Stock | Tin liên quan đến cổ phiếu, giao dịch, thanh khoản, định giá, khuyến nghị và nhà đầu tư. |

| Industry | Tin tức về ngành kinh doanh mà doanh nghiệp hoạt động. |

| Macro | Tin kinh tế vĩ mô như lãi suất, tỷ giá, lạm phát, GDP và chính sách tiền tệ. |



Các nhóm Industry và Macro cung cấp thông tin bối cảnh, không nhất thiết đề cập trực tiếp đến doanh nghiệp đang phân tích.



Ứng dụng có sẵn thông tin doanh nghiệp và ngành cho một số mã cổ phiếu phổ biến. Với mã chưa có trong danh sách, cần bổ sung thông tin doanh nghiệp và ngành tương ứng trong cấu hình của chương trình.



\### 2.3. Loại bỏ tin trùng lặp và xếp hạng mức độ liên quan



Sau khi thu thập, hệ thống thực hiện:



1\. Chuẩn hóa tiêu đề bài báo.

2\. Loại bỏ các tiêu đề trùng khớp chính xác.

3\. So sánh độ tương đồng giữa các tiêu đề để phát hiện bài viết gần trùng.

4\. Chấm điểm mức độ liên quan của từng bài.

5\. Lựa chọn danh sách bài báo phù hợp nhất theo giới hạn người dùng thiết lập.



Cơ chế so khớp gần đúng sử dụng độ tương đồng chuỗi và mức độ trùng lặp từ khóa, đồng thời xét khoảng cách thời gian xuất bản để hạn chế loại nhầm các sự kiện khác nhau.



\### 2.4. Phân tích cảm xúc bằng FinBERT và PhoBERT



Hệ thống sử dụng hai mô hình phù hợp với ngôn ngữ của tiêu đề và nội dung tóm tắt RSS:



| Ngôn ngữ | Mô hình | Phương thức |

|---|---|---|

| Tiếng Anh | ProsusAI/finbert | Hugging Face Inference API hoặc chạy Local |

| Tiếng Việt | FiinGroup/phobert-finetuned | Chạy Local |



Mỗi bài báo được phân loại thành ba nhãn cảm xúc:



\- \*\*Positive:\*\* Tích cực.

\- \*\*Negative:\*\* Tiêu cực.

\- \*\*Neutral:\*\* Trung lập.



Mô hình trả về xác suất của ba nhãn cảm xúc.



Đối với tiếng Anh, người dùng có thể chọn:

\- FinBERT Local: chạy mô hình trực tiếp trên máy tính.

\- Hugging Face API: gửi yêu cầu phân tích thông qua Inference API.



Nếu API gặp lỗi trong quá trình phân tích, hệ thống tự động chuyển sang FinBERT Local.



Tin tiếng Việt luôn được phân tích bằng PhoBERT tài chính chạy Local, không phụ thuộc vào lựa chọn API.



\### 2.5. Tính Sentiment Score



Điểm cảm xúc của từng bài báo được xác định bằng:



`Sentiment Score = P(Positive) - P(Negative)`



Trong đó:

\- P(Positive): xác suất tích cực.

\- P(Negative): xác suất tiêu cực.



Giá trị nằm trong khoảng từ -1 đến +1.



| Giá trị | Ý nghĩa |

|---|---|

| Gần +1 | Sắc thái tích cực mạnh |

| Gần 0 | Sắc thái trung lập hoặc cân bằng |

| Gần -1 | Sắc thái tiêu cực mạnh |



\### 2.6. Tổng hợp Sentiment Score có trọng số



Hệ thống không đơn thuần lấy trung bình tất cả bài báo.



Quy trình tính toán gồm hai bước:



\*\*Bước 1: Tính điểm trung bình có trọng số trong từng nhóm tin.\*\*



Các bài báo có mức độ liên quan cao hơn được tăng trọng số thông qua `relevance\_weight`.



Điểm của nhóm tin được tính bằng:



`Group Score = Σ(Article Score × Relevance Weight) / Σ(Relevance Weight)`



\*\*Bước 2: Kết hợp điểm của các nhóm tin.\*\*



Trọng số cơ sở được thiết lập như sau:



| Nhóm tin | Trọng số |

|---|---:|

| Company – Doanh nghiệp | 40% |

| Stock – Cổ phiếu | 30% |

| Industry – Ngành | 20% |

| Macro – Vĩ mô | 10% |



Công thức:



`Weighted Sentiment = Σ(Group Score × Group Weight) / Σ(Group Weight của các nhóm có dữ liệu)`



Nếu một nhóm không có bài báo hợp lệ, trọng số được chuẩn hóa lại trên các nhóm còn dữ liệu.



\### 2.7. Thống kê và theo dõi Sentiment theo thời gian



Ứng dụng cung cấp:

\- Tổng số bài báo được phân tích.

\- Số lượng Positive, Negative và Neutral.

\- Sentiment Score tổng hợp.

\- Điểm cảm xúc theo từng nhóm tin.

\- Phân bố nhãn cảm xúc.

\- Số lượng bài báo theo nhóm.



Ngoài ra, ứng dụng có phần Sentiment Score – Moving Average:



\- Tính Sentiment Score trung bình theo ngày.

\- Cho phép lựa chọn cửa sổ trung bình trượt 3, 5, 7, 14 hoặc 30 ngày lịch.

\- Cho phép thiết lập ngưỡng cảnh báo sentiment cực đoan.

\- Hiển thị đường trung bình trượt và các điểm cảnh báo khi vượt ngưỡng.



Ngày không có bài báo không được tự động gán Sentiment Score bằng 0 và không tham gia mẫu số tính trung bình. Đường trung bình trượt được giữ liên tục bằng cách sử dụng giá trị gần nhất khi cửa sổ không có quan sát mới.



\### 2.8. News Explorer và xuất dữ liệu



Tab News Explorer cho phép:

\- Xem danh sách bài báo thực sự được đưa vào mô hình.

\- Lọc theo nguồn tin.

\- Lọc theo nhóm tin.

\- Lọc theo nhãn cảm xúc.

\- Tìm kiếm tiêu đề.

\- Xem thông tin chi tiết và xác suất của từng nhãn.

\- Truy cập đường dẫn bài báo gốc.



Người dùng có thể tải kết quả phân tích dưới dạng CSV để phục vụ lưu trữ và xử lý dữ liệu tiếp theo.



\## 3. Công nghệ và mô hình sử dụng



| Thành phần | Công nghệ |

|---|---|

| Ngôn ngữ lập trình | Python |

| Giao diện ứng dụng | Streamlit |

| Xử lý dữ liệu | Pandas |

| Biểu đồ và trực quan hóa | Altair |

| Thu thập tin tức | Google News RSS |

| RSS parser | Feedparser |

| Gửi HTTP request | Requests |

| Mô hình tiếng Anh | ProsusAI/finbert |

| Mô hình tiếng Việt | FiinGroup/phobert-finetuned |

| API suy luận | Hugging Face Inference API |

| Mô hình chạy Local | Hugging Face Transformers và PyTorch |



\## 4. Cấu trúc dự án



```text

FinBERT-Vietnam-Stock-Demo/

│

├── app.py

│   └── Giao diện Streamlit và tích hợp các chức năng phân tích.

│

├── demo\_news\_finbert.py

│   └── Backend thu thập, lọc, xử lý tin tức và phân tích cảm xúc.

│

├── requirements.txt

│   └── Danh sách thư viện cần thiết.

│

├── README.md

│   └── Tài liệu hướng dẫn dự án.

│

├── .gitignore

│   └── Các file và thư mục không đưa lên Git.

│

└── output/

&#x20;   └── news\_sentiment\_results.csv (được tạo khi xuất dữ liệu bằng backend).

```



Thư mục `.venv` và `\_\_pycache\_\_` được tạo trong quá trình cài đặt hoặc chạy chương trình, không cần đưa lên GitHub.



\## 5. Yêu cầu hệ thống



\- Windows 10/11 hoặc hệ điều hành tương thích với Python.

\- Python 3.10 trở lên, khuyến nghị sử dụng Python 3.11 hoặc 3.12.

\- Kết nối Internet để thu thập tin tức và tải mô hình lần đầu.

\- RAM và dung lượng lưu trữ đủ để chạy các mô hình Transformers.

\- Nếu sử dụng Hugging Face API, cần có Hugging Face token và quyền truy cập Inference Provider tương ứng.



Lưu ý: Lần chạy đầu tiên có thể mất thêm thời gian để tải FinBERT và PhoBERT về máy. Các mô hình chạy Local cần tài nguyên máy tính phù hợp.



\## 6. Cài đặt và chạy ứng dụng trên Windows



\### Bước 1: Tải mã nguồn



Clone repository:



```powershell

git clone https://github.com/huyabcdxyz1234-code/FinBERT-Vietnam-Stock-Demo.git

```



Di chuyển vào thư mục dự án:



```powershell

cd FinBERT-Vietnam-Stock-Demo

```



\### Bước 2: Tạo môi trường ảo



```powershell

py -m venv .venv

```



\### Bước 3: Cập nhật pip



```powershell

.\\.venv\\Scripts\\python.exe -m pip install --upgrade pip

```



\### Bước 4: Cài đặt thư viện



```powershell

.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt

```



\### Bước 5: Khởi chạy ứng dụng



```powershell

.\\.venv\\Scripts\\python.exe -m streamlit run app.py

```



Sau khi khởi chạy thành công, Streamlit sẽ cung cấp địa chỉ truy cập ứng dụng trên trình duyệt, thường là:



`http://localhost:8501`



Không bắt buộc phải kích hoạt môi trường ảo bằng `Activate.ps1`; có thể gọi trực tiếp Python trong `.venv` như các lệnh trên.



\## 7. Hướng dẫn sử dụng



1\. Mở ứng dụng trên trình duyệt.

2\. Nhập mã cổ phiếu cần phân tích.

3\. Chọn ngày bắt đầu và ngày kết thúc.

4\. Chọn phạm vi tin tức: tất cả nhóm hoặc một nhóm cụ thể.

5\. Thiết lập số lượng bài báo tối đa.

6\. Chọn phương thức phân tích:

&#x20;  - FinBERT Local.

&#x20;  - Hugging Face API (có Local fallback).

7\. Nếu chọn Hugging Face API, nhập token vào trường được cung cấp. Token được nhập trong phiên chạy và không được ghi vào file CSV.

8\. Nhấn \*\*Thu thập tin và phân tích\*\*.

9\. Theo dõi tiến trình thu thập, lọc và phân tích.

10\. Xem kết quả tại các tab News Explorer, Phân tích cảm xúc, Thống kê và Pipeline.

11\. Nhấn \*\*Tải kết quả CSV\*\* để lưu dữ liệu.



\## 8. Dữ liệu đầu ra



Kết quả CSV có tên:



`news\_sentiment\_results.csv`



Các trường dữ liệu chính:



| Trường | Mô tả |

|---|---|

| title | Tiêu đề bài báo |

| source | Nguồn thu thập |

| published | Thời gian xuất bản |

| news\_type | Nhóm tin |

| summary | Tóm tắt RSS nếu có |

| relevance | Điểm mức độ liên quan |

| relevance\_weight | Trọng số mức độ liên quan |

| language | Ngôn ngữ bài báo |

| sentiment | Nhãn cảm xúc dự đoán |

| positive | Xác suất tích cực |

| negative | Xác suất tiêu cực |

| neutral | Xác suất trung lập |

| sentiment\_score | Điểm cảm xúc |

| analysis\_method | Phương thức hoặc mô hình đã sử dụng |

| link | Đường dẫn bài báo gốc |



File CSV được mã hóa UTF-8-SIG để thuận tiện mở bằng Microsoft Excel.



Lưu ý: Nút tải CSV trên giao diện Streamlit tạo file tải về từ kết quả của phiên phân tích hiện tại. Backend cũng có chức năng xuất file tại `output/news\_sentiment\_results.csv` khi sử dụng quy trình chạy độc lập.



\## 9. Hạn chế và lưu ý



\- Dữ liệu được thu thập từ Google News RSS, không phải cơ sở dữ liệu tin tức đầy đủ. Số lượng bài báo có thể bị giới hạn bởi nguồn RSS.

\- Việc tìm kiếm trong khoảng thời gian dài được chia theo tháng nhưng không bảo đảm thu thập đầy đủ tất cả bài báo đã xuất bản trong giai đoạn đó.

\- Hệ thống phân tích tiêu đề và phần tóm tắt được cung cấp qua RSS (nếu có), không tải và phân tích toàn văn bài báo.

\- Việc nhận diện ngôn ngữ và lọc tiêu đề có thể có sai sót.

\- Thuật toán loại trùng dựa trên tiêu đề nên có thể bỏ sót bài trùng hoặc loại nhầm những bài viết gần giống nhau nhưng đề cập các sự kiện khác nhau.

\- Tin ngành và vĩ mô phản ánh bối cảnh chung, không nhất thiết có tác động trực tiếp đến mã cổ phiếu được chọn.

\- Kết quả phân tích phụ thuộc vào chất lượng mô hình, dữ liệu đầu vào và cách phân loại tin.

\- Mô hình chưa được hiệu chỉnh để dự báo lợi suất hoặc biến động giá cổ phiếu.



\*\*Quan trọng:\*\* Sentiment Score chỉ phản ánh sắc thái tích cực hoặc tiêu cực của các tin tức được thu thập và phân tích. Đây không phải là dự báo giá cổ phiếu, tín hiệu giao dịch hay khuyến nghị đầu tư. Cần đánh giá mô hình trên tập dữ liệu tài chính có nhãn trước khi sử dụng trong nghiên cứu định lượng.



\## 10. Tác giả và mã nguồn



\*\*GitHub Repository:\*\*



https://github.com/huyabcdxyz1234-code/FinBERT-Vietnam-Stock-Demo



Dự án được phát triển phục vụ mục đích học tập và nghiên cứu ứng dụng NLP trong phân tích tin tức tài chính và thị trường chứng khoán Việt Nam.

