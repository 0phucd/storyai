import asyncio
import sys
from direct_mcp_timeline import DirectMCPTimeline

async def test_direct_mcp():
    """
    Test luồng trực tiếp từ MCP đến timeline
    """
    # Lấy chủ đề từ tham số dòng lệnh hoặc sử dụng mặc định
    topic = sys.argv[1] if len(sys.argv) > 1 else "Vụ bê bối kẹo KERA"
    milestone_count = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    
    print(f"=== TEST DIRECT MCP TIMELINE ===")
    print(f"Chủ đề: {topic}")
    print(f"Số mốc: {milestone_count}")
    
    # Khởi tạo DirectMCPTimeline
    timeline_generator = DirectMCPTimeline()
    
    # Tạo timeline
    print("\nĐang tạo timeline...")
    result = await timeline_generator.generate_timeline(topic, milestone_count)
    
    # In kết quả
    print("\n=== KẾT QUẢ TIMELINE ===\n")
    print(result)
    
    # Lưu kết quả vào file
    output_file = f"direct_timeline_{topic.replace(' ', '_')}.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(result)
    print(f"\nĐã lưu kết quả vào file: {output_file}")

if __name__ == "__main__":
    # Chạy test
    asyncio.run(test_direct_mcp()) 