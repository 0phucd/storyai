# Timeline Generator và Editor

Công cụ tạo và chỉnh sửa timeline tự động sử dụng LangChain và MCP.

## Tính năng

- **Tạo timeline tự động** từ chủ đề với nhiều mốc thời gian chi tiết
- **Tạo timeline với focus** tập trung vào người cụ thể
- **Chỉnh sửa timeline** sau khi đã tạo:
  - Chỉnh sửa mốc thời gian cụ thể
  - Thêm mốc thời gian mới
  - Chỉnh sửa phần tổng quan hoặc các phần khác

## Cài đặt

1. Cài đặt các thư viện cần thiết:

```bash
pip install langchain openai python-dotenv
```

2. Tạo file `.env` với API key cần thiết:

```
OPENAI_API_KEY=your_api_key_here
```

## Sử dụng qua dòng lệnh

### 1. Tạo timeline mới

```bash
python direct_mcp_timeline.py create --topic "bê bối kẹo kera" --milestones 6 --type chronological
```

Tham số:
- `--topic`: Chủ đề của timeline (bắt buộc)
- `--milestones`: Số mốc thời gian (mặc định: 8)
- `--type`: Loại timeline - "chronological" (theo thời gian) hoặc "storyline" (theo diễn biến) (mặc định: chronological)

### 2. Tạo timeline với focus vào người cụ thể

```bash
python direct_mcp_timeline.py focus --topic "bê bối kẹo kera" --people "Hoa hậu Nguyễn Thúc Thùy Tiên" --milestones 5
```

Tham số:
- `--topic`: Chủ đề của timeline (bắt buộc)
- `--people`: Người cần tập trung, phân cách bằng dấu phẩy nếu có nhiều người (bắt buộc)
- `--milestones`: Số mốc thời gian (mặc định: 8)

### 3. Chỉnh sửa mốc thời gian cụ thể

```bash
python direct_mcp_timeline.py edit --topic "bê bối kẹo kera" --marker "**[Ngày 18-5]**: Phát hiện kẹo Kera chứa ma túy" --content "Nội dung chi tiết mới cho mốc này..."
```

Tham số:
- `--topic`: Chủ đề của timeline (bắt buộc)
- `--marker`: Đánh dấu mốc cần chỉnh sửa, phải chính xác với tiêu đề trong file (bắt buộc)
- `--content`: Nội dung mới cho mốc thời gian (bắt buộc)

### 4. Thêm mốc thời gian mới

```bash
python direct_mcp_timeline.py add --topic "bê bối kẹo kera" --time "Ngày 10-6" --title "Tiêu đề mốc mới" --content "Nội dung chi tiết cho mốc mới..."
```

Tham số:
- `--topic`: Chủ đề của timeline (bắt buộc)
- `--time`: Thời gian của mốc mới, ví dụ: "Ngày 10-6" (bắt buộc)
- `--title`: Tiêu đề của mốc mới (bắt buộc)
- `--content`: Nội dung chi tiết của mốc mới (bắt buộc)

### 5. Chỉnh sửa phần cụ thể của timeline

```bash
python direct_mcp_timeline.py edit-section --topic "bê bối kẹo kera" --section "## Tổng quan" --content "Nội dung mới cho phần tổng quan..." --type replace
```

Tham số:
- `--topic`: Chủ đề của timeline (bắt buộc)
- `--section`: Phần cần chỉnh sửa, phải chính xác với tiêu đề trong file (bắt buộc)
- `--content`: Nội dung mới cho phần đó (bắt buộc)
- `--type`: Loại chỉnh sửa - "replace" (thay thế) hoặc "append" (bổ sung) (mặc định: replace)

## Sử dụng qua API

Bạn cũng có thể sử dụng các phương thức trong code Python:

```python
import asyncio
from direct_mcp_timeline import DirectMCPTimeline

async def example():
    timeline = DirectMCPTimeline()
    
    # Tạo timeline mới
    result = await timeline.generate_timeline("bê bối kẹo kera", milestone_count=5)
    
    # Chỉnh sửa mốc thời gian
    await timeline.edit_milestone(
        "bê bối kẹo kera", 
        "**[Ngày 18-5]**: Phát hiện kẹo Kera chứa ma túy",
        "Nội dung chi tiết mới..."
    )
    
    # Thêm mốc thời gian mới
    await timeline.add_new_milestone(
        "bê bối kẹo kera",
        "Ngày 10-6",
        "Tiêu đề mốc mới",
        "Nội dung chi tiết mới..."
    )
    
    # Đóng kết nối
    await timeline.close()

if __name__ == "__main__":
    asyncio.run(example())
```

## Lưu ý

- Timeline được lưu dưới dạng file Markdown (.md) trong thư mục hiện tại
- Khi chỉnh sửa, phải cung cấp chính xác tên chủ đề và đánh dấu mốc thời gian
- Nội dung được tự động làm sạch để đảm bảo không có năm bị thêm vào sai lệch

---

# AI Big Story Timeline Project

## 📚 Mục đích dự án

Dự án giúp tạo **timeline (dòng thời gian)** hoặc **bài viết phân tích chuyên sâu** về một chủ đề bất kỳ, sử dụng AI (OpenAI, LangChain) và tích hợp với hệ thống MCP.  
Hệ thống hỗ trợ cả API và giao diện web (nếu có), đồng thời ghi log/tracing để dễ dàng kiểm soát và mở rộng.

---

## 🗂️ Cấu trúc dự án

- **app.py**  
  File chính, chạy FastAPI server, cung cấp API tạo timeline, kiểm tra trạng thái job, quản lý luồng xử lý.

- **mcp_timeline_integration.py**  
  Tích hợp với hệ thống MCP để lấy/gửi dữ liệu timeline, định nghĩa các class kết nối MCP.

- **direct_mcp_timeline.py**  
  Luồng tạo timeline sử dụng LangChain Agent (AI), không qua MCP.

- **langchain_mcp_agent.py**  
  Định nghĩa agent LangChain để tạo timeline hoặc bài viết phân tích.

- **send_log_loki.py**  
  Gửi log về hệ thống Loki (giám sát/log tập trung).

- **send_trace_to_tempo.py**  
  Gửi trace (theo dõi luồng) về hệ thống Tempo (quan sát/phân tích hiệu năng).

- **templates/**  
  Chứa các file HTML template cho giao diện web (nếu có).

- **requirements.txt**  
  Danh sách các thư viện Python cần cài đặt.

- **README.md**  
  Tài liệu hướng dẫn sử dụng dự án.

---

## 🚀 Hướng dẫn cài đặt & chạy dự án

### 1. Tạo môi trường ảo (khuyên dùng)

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

### 2. Cài đặt các thư viện cần thiết

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Tạo file `.env` và điền API key OpenAI

Tạo file `.env` ở thư mục gốc với nội dung:
```
OPENAI_API_KEY=your-real-openai-api-key
```

### 4. Chạy server FastAPI

```bash
uvicorn app:app --reload
```

### 5. Truy cập tài liệu API

Mở trình duyệt và vào: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🔗 Các API chính

- **POST `/api/timeline/mcp/sync`**  
  Tạo timeline sử dụng MCP (đồng bộ).

- **POST `/api/timeline/agent/sync`**  
  Tạo timeline sử dụng LangChain Agent (đồng bộ).

- **GET `/api/timeline/{job_id}`**  
  Kiểm tra trạng thái và kết quả của một job tạo timeline.

- **(Có thể có thêm các endpoint khác, xem chi tiết trong file `app.py` và tài liệu Swagger)**

---

## ⚙️ Quy trình hoạt động

1. **Người dùng gửi yêu cầu tạo timeline** (qua API hoặc web).
2. **Hệ thống nhận request, tạo một job mới** với mã `job_id`.
3. **Job được xử lý**:  
   - Nếu chọn MCP, gọi tới hệ thống MCP để lấy dữ liệu.
   - Nếu chọn Agent, dùng LangChain + OpenAI để tạo timeline.
4. **Kết quả được lưu lại** và trả về cho người dùng.
5. **Log và trace** được ghi lại để giám sát, debug và tối ưu hệ thống.

---

## 📝 Ghi chú cho người mới

- **Job**: Mỗi lần tạo timeline là một "job", có mã `job_id` riêng để tra cứu trạng thái/kết quả.
- **Log/Trace**: Hệ thống có ghi log (Loki) và trace (Tempo) để dễ kiểm soát, debug.
- **Nếu gặp lỗi thiếu thư viện**: kiểm tra lại file `requirements.txt` và cài đủ các package.
- **API key OpenAI**: Bắt buộc phải có để sử dụng các tính năng AI.

---

## 🧩 Danh sách các thư viện cần thiết (`requirements.txt`)

```text
fastapi>=0.110.0
uvicorn>=0.24.0
python-multipart
jinja2

langchain
langchain-openai
langchain-community
langchain-core
langchain-text-splitters
langsmith
openai

httpx
websockets
sse-starlette

mcp

python-dotenv
opentelemetry-api
opentelemetry-sdk
opentelemetry-exporter-otlp
grpcio

pydantic>=2.0
asyncio-extras

pytest
pytest-asyncio
```
prometheus_client
pip install python-snappy

if you have this problem
If this call came from a _pb2.py file, your generated code is out of date and must be regenerated with protoc >= 3.19.0.
If you cannot immediately regenerate your protos, some other possible workarounds are:
 1. Downgrade the protobuf package to 3.20.x or lower.
 2. Set PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python (but this will use pure-Python parsing and will be much slower).
u can:
uv pip install "protobuf>=3.20.0,<3.21.0"
---
