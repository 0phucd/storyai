import asyncio
from direct_mcp_timeline import DirectMCPTimeline

async def test_edit_timeline():
    """Test các chức năng chỉnh sửa timeline"""
    try:
        print("Khởi tạo timeline generator...")
        timeline = DirectMCPTimeline()
        
        topic = "bê bối kẹo kera"
        print(f"Chủ đề: {topic}")
        
        # 1. Chỉnh sửa một mốc thời gian cụ thể
        print("\n1. Chỉnh sửa mốc thời gian 'Phát hiện kẹo Kera chứa ma túy'...")
        milestone_marker = "**[Ngày 18-5]**: Phát hiện kẹo Kera chứa ma túy"
        new_content = """Kẹo Kera bắt đầu xuất hiện tại nhiều cửa hàng trên toàn quốc và được quảng cáo như một sản phẩm kẹo cao cấp nhập khẩu. Sản phẩm có giá bán cao hơn nhiều so với các loại kẹo thông thường, được đóng gói bắt mắt với nhiều màu sắc và hình dạng khác nhau.

Sau khi nhận được nhiều phản ánh từ phụ huynh về việc con em họ có biểu hiện bất thường sau khi ăn kẹo này, cơ quan chức năng đã tiến hành kiểm tra và phát hiện kẹo Kera có chứa chất ma túy tổng hợp nguy hiểm.

Tiến sĩ Nguyễn Văn X, chuyên gia phân tích từ Viện Kiểm nghiệm cho biết: "Các mẫu kẹo Kera được gửi đến phòng thí nghiệm của chúng tôi đều chứa hàm lượng đáng kể chất ma túy tổng hợp, có thể gây ảo giác và nghiện cho người sử dụng, đặc biệt nguy hiểm với trẻ em."

Nguồn: Báo Công an Nhân dân, VnExpress, Bộ Y tế"""
        
        result = await timeline.edit_milestone(topic, milestone_marker, new_content)
        print("Đã chỉnh sửa thành công mốc thời gian!")
        
        # 2. Thêm mốc thời gian mới
        print("\n2. Thêm mốc thời gian mới...")
        time_marker = "Ngày 5-6"
        title = "Tăng cường kiểm soát kẹo nhập khẩu"
        content = """Sau vụ bê bối kẹo Kera, Bộ Y tế phối hợp với Tổng cục Hải quan đã ban hành quy định mới về kiểm soát chặt chẽ các sản phẩm bánh kẹo nhập khẩu, đặc biệt là các sản phẩm không rõ nguồn gốc xuất xứ.

Theo quy định mới, tất cả các lô hàng bánh kẹo nhập khẩu phải được kiểm nghiệm an toàn thực phẩm trước khi được phép lưu thông trên thị trường. Các cơ sở kinh doanh phải có đầy đủ giấy tờ chứng minh nguồn gốc xuất xứ của sản phẩm.

Ông Trần Văn Y, đại diện Cục An toàn thực phẩm cho biết: "Chúng tôi sẽ tăng cường thanh kiểm tra đột xuất các cơ sở kinh doanh bánh kẹo, đặc biệt là các cửa hàng gần trường học. Bất kỳ sản phẩm nào không rõ nguồn gốc xuất xứ sẽ bị thu hồi và xử lý nghiêm theo quy định."

Nguồn: Bộ Y tế, Báo Sức khỏe & Đời sống"""
        
        result = await timeline.add_new_milestone(topic, time_marker, title, content)
        print("Đã thêm thành công mốc thời gian mới!")
        
        # 3. Chỉnh sửa phần tổng quan
        print("\n3. Chỉnh sửa phần tổng quan...")
        section_to_edit = "## Tổng quan"
        new_overview = """Timeline được tạo tự động bởi LangChain Agent sử dụng MCP.

Vụ bê bối kẹo Kera là một trong những vụ việc gây chấn động dư luận liên quan đến an toàn thực phẩm và ma túy. Sự việc không chỉ gây hoang mang trong cộng đồng mà còn đặt ra nhiều câu hỏi về công tác quản lý thị trường và bảo vệ sức khỏe người tiêu dùng, đặc biệt là trẻ em và thanh thiếu niên."""
        
        result = await timeline.edit_timeline_content(topic, section_to_edit, new_overview, "replace")
        print("Đã chỉnh sửa thành công phần tổng quan!")
        
        print("\nHoàn tất kiểm tra các chức năng chỉnh sửa timeline!")
        await timeline.close()
        
    except Exception as e:
        print(f"Lỗi: {str(e)}")

if __name__ == "__main__":
    asyncio.run(test_edit_timeline()) 