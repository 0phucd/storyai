import asyncio
import os
from dotenv import load_dotenv

# Import MCP integration module
from mcp_timeline_integration import MCPTimelineIntegration

# Load environment variables
load_dotenv()

async def main():
    """Demo trực tiếp sử dụng MCP với LangChain"""
    print("=== DEMO MCP TIMELINE WITH LANGCHAIN ===\n")
    
    # Khởi tạo đối tượng tích hợp MCP với namespace đã xác nhận hoạt động
    integration = MCPTimelineIntegration()
    # Sửa namespace của client để đảm bảo kết nối
    integration.mcp_client.namespace = "http://172.26.33.18:2302/mcp/"
    
    # Các chủ đề và mốc để demo
    demo_topics = [
        {
            "topic": "Tiểu sử Sơn Tùng MTP",
            "milestones": ["Ra mắt ca khúc Lạc trôi", "Thành lập công ty M-TP Entertainment"],
            "total_milestones": 5
        },
        {
            "topic": "Vụ bê bối kẹo KERA tại Việt Nam",
            "milestones": [],
            "total_milestones": 5
        },
        {
            "topic": "Sự nghiệp của Hồ Ngọc Hà",
            "milestones": ["Ra mắt album đầu tay", "Làm huấn luyện viên The Voice"],
            "total_milestones": 6
        }
    ]
    
    # Chọn chủ đề để chạy demo
    demo_topic = demo_topics[0]  # Chọn chủ đề đầu tiên, có thể thay đổi index để demo chủ đề khác
    
    print(f"Chủ đề: {demo_topic['topic']}")
    print(f"Các mốc gợi ý: {', '.join(demo_topic['milestones']) if demo_topic['milestones'] else 'Không có'}")
    print(f"Tổng số mốc: {demo_topic['total_milestones']}")
    print("\nĐang kết nối với MCP...")
    
    try:
        # Gọi phương thức tạo timeline
        result = await integration.generate_timeline(
            user_topic=demo_topic['topic'],
            total_milestones=demo_topic['total_milestones'],
            user_milestones_list=demo_topic['milestones']
        )
        
        print("\n=== TIMELINE RESULT ===\n")
        print(result)
        
        # Lưu kết quả vào file để tiện xem lại
        output_file = f"timeline_result_{demo_topic['topic'].replace(' ', '_')}.txt"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"\nĐã lưu kết quả vào file: {output_file}")
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main()) 