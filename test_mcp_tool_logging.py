import asyncio
import os
import json
from dotenv import load_dotenv
from mcp_timeline_integration import MCPClient
from mcp_logger import mcp_logger
import sys

# Load environment variables
load_dotenv()

async def test_tool_logging():
    """Test gọi tool và log kết quả vào JSON"""
    
    print("=== TEST MCP TOOL LOGGING ===")
    
    # Tạo thư mục logs nếu chưa tồn tại
    if not os.path.exists("mcp_logs"):
        os.makedirs("mcp_logs")
    
    # Khởi tạo client với namespace đã xác nhận hoạt động
    client = MCPClient(namespace="http://172.26.33.18:2302/mcp/")
    
    try:
        # Kết nối đến MCP
        print("\nKết nối đến MCP...")
        connected = await client.connect()
        if not connected:
            print("Không thể kết nối đến MCP")
            return
            
        # Lấy các câu query để kiểm tra từ tham số dòng lệnh hoặc sử dụng danh sách mặc định
        queries = sys.argv[1:] if len(sys.argv) > 1 else [
            "Sơn Tùng MTP",
            "Vụ bê bối kẹo KERA",
            "Chiến tranh Nga-Ukraine mới nhất",
            "AI Việt Nam"
        ]
            
        # Thử với một vài query khác nhau
        for i, query in enumerate(queries):
            print(f"\n[{i+1}/{len(queries)}] Gọi get_big_story với query: '{query}'")
            
            try:
                result = await client.get_big_story(query)
                
                if isinstance(result, dict) and "error" in result:
                    print(f"⚠️ Lỗi: {result['error']}")
                else:
                    print(f"✅ Tool call thành công:")
                    
                    # In ra thông tin tóm tắt về kết quả
                    result_type = type(result).__name__
                    keys = list(result.keys()) if isinstance(result, dict) else []
                    
                    print(f"  - Kiểu dữ liệu: {result_type}")
                    print(f"  - Các trường: {', '.join(keys[:5])}{'...' if len(keys) > 5 else ''}")
                    
                    # Hiển thị thông tin về nội dung (nếu có)
                    if isinstance(result, dict) and "content" in result:
                        content = result["content"]
                        if isinstance(content, list):
                            content_count = len(content)
                            print(f"  - Số lượng content items: {content_count}")
                            
                            # Hiển thị mẫu nội dung đầu tiên
                            if content_count > 0:
                                first_item = content[0]
                                item_preview = str(first_item)[:100] + "..." if len(str(first_item)) > 100 else str(first_item)
                                print(f"  - Mẫu nội dung đầu tiên: {item_preview}")
            
            except Exception as e:
                print(f"❌ Lỗi khi gọi tool: {str(e)}")
        
        # In ra danh sách các file log đã tạo
        log_files = [f for f in os.listdir("mcp_logs") if f.endswith(".json")]
        log_files.sort(reverse=True)  # Sắp xếp theo thời gian mới nhất
        
        print("\n=== CÁC FILE LOG ĐÃ TẠO ===")
        for i, log_file in enumerate(log_files[:5]):  # Chỉ hiển thị 5 file mới nhất
            print(f"{i+1}. {log_file}")
            
        if len(log_files) > 5:
            print(f"... và {len(log_files) - 5} file khác")
            
        # Mở file log mới nhất để kiểm tra
        if log_files:
            newest_log = os.path.join("mcp_logs", log_files[0])
            print(f"\nMở file log mới nhất: {newest_log}")
            
            try:
                with open(newest_log, "r", encoding="utf-8") as f:
                    log_data = json.load(f)
                
                # In ra thông tin cơ bản
                print(f"⏰ Thời gian: {log_data.get('timestamp', 'N/A')}")
                print(f"🔧 Tool: {log_data.get('tool_name', 'N/A')}")
                print(f"🔍 Query: {log_data.get('query', 'N/A')}")
                print(f"✅ Thành công: {log_data.get('success', False)}")
                
                # In hướng dẫn mở file để xem chi tiết
                print(f"\n⭐ Mở thư mục 'mcp_logs' để xem tất cả các file log JSON.")
                print(f"⭐ Mỗi lần gọi tool sẽ tạo ra một file log riêng với kết quả đầy đủ.")
                
            except Exception as e:
                print(f"Lỗi khi đọc file log: {str(e)}")
        
    except Exception as e:
        print(f"❌ Lỗi: {str(e)}")
    finally:
        # Luôn đóng kết nối khi hoàn thành
        await client.disconnect()

if __name__ == "__main__":
    # Chạy test
    asyncio.run(test_tool_logging()) 