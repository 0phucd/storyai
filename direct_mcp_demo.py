import asyncio
import sys
import os
from direct_mcp_timeline import DirectMCPTimeline

async def main():
    """
    Demo tạo timeline trực tiếp từ MCP với giao diện dòng lệnh đơn giản
    """
    print("=== DEMO TẠO TIMELINE TRỰC TIẾP TỪ MCP ===")
    print("Nhập chủ đề để tạo timeline hoặc 'q' để thoát.")
    
    while True:
        # Nhận input từ người dùng
        topic = input("\nNhập chủ đề (ví dụ: 'Vụ bê bối kẹo KERA'): ")
        
        # Kiểm tra nếu người dùng muốn thoát
        if topic.lower() in ['q', 'quit', 'exit']:
            print("Tạm biệt!")
            break
            
        if not topic:
            print("Vui lòng nhập chủ đề!")
            continue
            
        # Hỏi số lượng mốc thời gian
        try:
            milestone_count = input("Số mốc thời gian (mặc định: 5): ")
            milestone_count = int(milestone_count) if milestone_count else 5
        except ValueError:
            print("Giá trị không hợp lệ, sử dụng mặc định: 5")
            milestone_count = 5
        
        # Khởi tạo DirectMCPTimeline
        timeline_generator = DirectMCPTimeline()
        
        try:
            # Hiển thị thông báo đang xử lý
            print(f"\nĐang tạo timeline cho chủ đề: '{topic}' với {milestone_count} mốc thời gian...")
            print("Vui lòng đợi trong giây lát...")
            
            # Tạo timeline
            result = await timeline_generator.generate_timeline(topic, milestone_count)
            
            # Hiển thị kết quả
            print("\n=== KẾT QUẢ TIMELINE ===\n")
            print(result)
            
            # Lưu kết quả vào file
            output_file = f"timeline_{topic.replace(' ', '_')}.md"
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(result)
            print(f"\nĐã lưu kết quả vào file: {output_file}")
            
            # Hỏi người dùng có muốn mở file không
            open_file = input("\nBạn có muốn mở file kết quả không? (y/n): ")
            if open_file.lower() in ['y', 'yes']:
                # Mở file với ứng dụng mặc định
                os.system(f'start {output_file}')
                
        except Exception as e:
            print(f"\nLỗi khi tạo timeline:62 {str(e)}")
            
        print("\n" + "-" * 50)

if __name__ == "__main__":
    # Chạy demo
    asyncio.run(main()) 