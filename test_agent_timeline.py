import asyncio
import sys
from langchain_mcp_agent import MCPTimelineAgent
from direct_mcp_timeline import DirectMCPTimeline

async def test_agent_directly():
    """
    Test trực tiếp MCPTimelineAgent
    """
    print("=== TEST LANGCHAIN AGENT TRỰC TIẾP ===")
    
    # Lấy chủ đề từ command line hoặc sử dụng mặc định
    topic = sys.argv[1] if len(sys.argv) > 1 else "Vụ bê bối kẹo KERA"
    milestone_count = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    
    print(f"Chủ đề: {topic}")
    print(f"Số mốc: {milestone_count}")
    
    # Khởi tạo agent
    agent = MCPTimelineAgent()
    
    try:
        # Tạo timeline
        print("\nĐang tạo timeline bằng Agent...")
        result = await agent.generate_timeline(topic, milestone_count)
        
        print("\n=== KẾT QUẢ TỪ AGENT ===")
        print(result)
        
    except Exception as e:
        print(f"Lỗi: {str(e)}")
    finally:
        await agent.close()

async def test_direct_timeline_with_agent():
    """
    Test DirectMCPTimeline với Agent
    """
    print("\n=== TEST DIRECT MCP TIMELINE VỚI AGENT ===")
    
    # Lấy chủ đề từ command line hoặc sử dụng mặc định
    topic = sys.argv[1] if len(sys.argv) > 1 else "Hoa hậu Thùy Tiên bị khởi tố"
    milestone_count = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    
    print(f"Chủ đề: {topic}")
    print(f"Số mốc: {milestone_count}")
    
    # Khởi tạo DirectMCPTimeline
    timeline_generator = DirectMCPTimeline()
    
    try:
        # Tạo timeline
        print("\nĐang tạo timeline...")
        result = await timeline_generator.generate_timeline(topic, milestone_count)
        
        print("\n=== KẾT QUẢ TIMELINE ===")
        print(result)
        
    except Exception as e:
        print(f"Lỗi: {str(e)}")
    finally:
        await timeline_generator.close()

async def compare_methods():
    """
    So sánh cả hai phương pháp
    """
    topic = "Vụ án Trương Mỹ Lan"
    milestone_count = 5
    
    print("=== SO SÁNH HAI PHƯƠNG PHÁP ===")
    print(f"Chủ đề: {topic}")
    print(f"Số mốc: {milestone_count}")
    
    # Test 1: Agent trực tiếp
    print("\n--- PHƯƠNG PHÁP 1: AGENT TRỰC TIẾP ---")
    agent = MCPTimelineAgent()
    try:
        result1 = await agent.generate_timeline(topic, milestone_count)
        print("Kết quả Agent:", result1[:200] + "..." if len(result1) > 200 else result1)
    except Exception as e:
        print(f"Lỗi Agent: {str(e)}")
    finally:
        await agent.close()
    
    # Test 2: DirectMCPTimeline với Agent
    print("\n--- PHƯƠNG PHÁP 2: DIRECT MCP TIMELINE VỚI AGENT ---")
    timeline_gen = DirectMCPTimeline()
    try:
        result2 = await timeline_gen.generate_timeline(topic, milestone_count)
        print("Kết quả DirectMCP:", result2[:200] + "..." if len(result2) > 200 else result2)
    except Exception as e:
        print(f"Lỗi DirectMCP: {str(e)}")
    finally:
        await timeline_gen.close()

async def main():
    """
    Chạy tất cả tests
    """
    if len(sys.argv) > 1 and sys.argv[-1] == "--compare":
        await compare_methods()
    elif len(sys.argv) > 1 and sys.argv[-1] == "--agent-only":
        await test_agent_directly()
    else:
        # Test cả hai
        await test_agent_directly()
        print("\n" + "="*50 + "\n")
        await test_direct_timeline_with_agent()

if __name__ == "__main__":
    print("Bắt đầu test Agent Timeline System...")
    print("Cách sử dụng:")
    print("python test_agent_timeline.py [chủ_đề] [số_mốc] [--compare|--agent-only]")
    print()
    
    asyncio.run(main()) 