# RAG Paradigm Evaluation Framework (Hệ Thống Đánh Giá Các Phương Pháp RAG)

Hệ thống này cung cấp một framework chuẩn hóa để đánh giá và so sánh hiệu năng của ba mô hình Retrieval-Augmented Generation (RAG) khác nhau:
1. **Naive RAG**: Tìm kiếm vector truyền thống dựa trên dense embedding.
2. **LightRAG**: Tìm kiếm kết hợp đồ thị thực thể - quan hệ và cấu trúc ngữ nghĩa toàn cục.
3. **GraphRAG**: Tìm kiếm đồ thị tri thức có cấu trúc sử dụng phân cụm cộng đồng, duyệt BFS và xếp hạng lại theo độ trung tâm.

Bộ benchmark sử dụng tập dữ liệu gồm **60 câu hỏi** xây dựng trên các bài báo Wikipedia về AI/ML.

---

## 🛠️ Yêu cầu hệ thống (Prerequisites)

1. **Python 3.10+**
2. **Ollama**: Dùng để chạy mô hình ngôn ngữ lớn (LLM) nội địa cho việc tạo câu trả lời và đánh giá.
   - Tải và cài đặt Ollama từ [ollama.com](https://ollama.com/).
   - Pull mô hình mặc định:
     ```bash
     ollama pull qwen2.5:3b
     ```
   *(Đảm bảo dịch vụ Ollama đang chạy tại `http://localhost:11434`)*

---

## ⚙️ Cài đặt (Installation)

1. Cài đặt các thư viện cần thiết:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Hướng dẫn chạy (Execution Guide)

Hệ thống sử dụng file orchestrator `run.py` để điều phối toàn bộ quy trình qua các bước sau. Hãy thay thế `<system>` bằng `naive`, `light`, hoặc `graph` tương ứng với hệ thống RAG bạn muốn chạy.

### Các bước chạy chính:

1. **Bước 0: Xác thực dữ liệu (Grounding Validation)**
   Kiểm tra tính chính xác của các câu trả lời mẫu trong bộ dữ liệu nguồn.
   ```bash
   python run.py --stage validate
   ```

2. **Bước 1: Xây dựng Index (Index Construction)**
   Xây dựng cơ sở dữ liệu/đồ thị tri thức cho hệ thống RAG được chọn.
   ```bash
   python run.py --stage index --system <system>
   ```

3. **Bước 2: Chạy truy vấn (Query Execution)**
   Chạy câu hỏi kiểm thử qua hệ thống để sinh câu trả lời.
   ```bash
   python run.py --stage query --system <system>
   ```

4. **Bước 3: Đánh giá kết quả (Evaluation & Judging)**
   Sử dụng LLM-as-a-judge kết hợp các bộ số đo để chấm điểm.
   ```bash
   python run.py --stage evaluate --system <system>
   ```

5. **Bước 4: Xem báo cáo tổng hợp (Performance Summary)**
   In ra bảng thống kê hiệu năng chi tiết.
   ```bash
   python run.py --stage summary --system <system>
   ```

---

### 🧪 Chạy kiểm thử độc lập (Verification Tests)

Để kiểm tra nhanh tính đúng đắn của code và các component mà không cần chạy toàn bộ pipeline:
* **Kiểm thử LightRAG & NaiveRAG**:
  ```bash
  python verify_light_rag.py
  ```
* **Kiểm thử GraphRAG**:
  ```bash
  python verify_graph_rag.py
  ```

