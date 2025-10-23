import asyncio
import os
from dotenv import load_dotenv
from mcp_timeline_integration import MCPClient

# Load environment variables
load_dotenv()

async def test_connection():
    """Test kết nối đến MCP server"""
    print("=== TEST MCP CONNECTION ===")
    
    # Thử kết nối với nhiều namespace khác nhau
    namespaces = [
        "http://172.26.33.18:2302/mcp/",
        "example/mcp",
        "mcp",
        "172.26.33.18:2302/mcp/",
    ]
    
    successful = False
    
    for namespace in namespaces:
        print(f"\nThử kết nối với namespace: {namespace}")
        client = MCPClient(namespace=namespace)
        
        try:
            # Thử kết nối
            connected = await client.connect()
            if not connected:
                print(f"⚠️ Không thể kết nối đến {namespace}")
                continue
                
            # Thử gọi tool đơn giản
            query = "Sơn Tùng MTP"
            print(f"Gọi get_big_story với query: '{query}'")
            result = await client.get_big_story(query)
            
            if isinstance(result, dict) and "error" in result:
                print(f"⚠️ Lỗi khi gọi tool: {result['error']}")
            else:
                print(f"✅ Kết nối và gọi tool thành công với namespace: {namespace}")
                print(f"Nhận được {type(result).__name__} với các thuộc tính: {list(result.keys()) if isinstance(result, dict) else 'không phải dictionary'}")
                successful = True
        except Exception as e:
            print(f"❌ Lỗi: {str(e)}")
        finally:
            # Luôn đóng kết nối khi hoàn thành
            await client.disconnect()
    
    if successful:
        print("\n✅ Đã kết nối thành công với ít nhất một namespace")
    else:
        print("\n❌ Không thể kết nối đến bất kỳ namespace nào")

if __name__ == "__main__":
    # Chạy kiểm tra kết nối
    asyncio.run(test_connection()) 