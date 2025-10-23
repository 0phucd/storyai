import asyncio
import json
import os
import re
import traceback
from datetime import datetime
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
import random
import argparse

# LangChain imports
from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

# Import MCP Agent
from langchain_mcp_agent import MCPTimelineAgent
from send_log_loki import send_log_to_loki
from opentelemetry import trace
from send_trace_to_tempo import tracer

# Thay đổi import để phù hợp với cấu trúc thư mục
try:
    from shared.llm import get_langchain_chat_model
    from shared.browser_tool import get_browser_tool
except ModuleNotFoundError:
    # Fallback to local imports
    from mcp_timeline_integration import get_langchain_chat_model, get_browser_tool

from mcp_logger import MCPLogger
from timeline_post_processing import post_process_timeline, _remove_fabricated_years as remove_fabricated_years, ensure_source_citations, detect_fabricated_content

# Load environment variables
load_dotenv()

# Check required environment variables
OPENAI_API_KEY = ""
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required")

class DirectMCPTimeline:
    """
    Tạo timeline trực tiếp từ MCP sử dụng LangChain Agent
    """
    
    def __init__(self, model_name="gpt-4o", log_dir="mcp_timeline_logs"):
        """
        Khởi tạo với model và thư mục log
        """
        self.model_name = model_name
        self.log_dir = log_dir
        
        # Tạo thư mục log chính nếu chưa tồn tại
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
            
        # Tạo thư mục log riêng cho phiên làm việc hiện tại
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_log_dir = os.path.join(log_dir, f"session_{self.session_id}")
        if not os.path.exists(self.session_log_dir):
            os.makedirs(self.session_log_dir)
            
        # Khởi tạo MCP Agent với thư mục log phiên
        self.agent = MCPTimelineAgent(model_name=model_name, log_dir=self.session_log_dir)
        
        # Khởi tạo LLM cho enhancement
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0.2,
            openai_api_key=OPENAI_API_KEY
        )
    
    async def generate_timeline(self, topic: str, milestone_count: int = 8, timeline_type: str = "chronological") -> str:
        """
        Tạo timeline cho một chủ đề sử dụng LangChain Agent
        Agent sẽ tự quyết định tool nào cần dùng
        
        Args:
            topic: Chủ đề cần tạo timeline
            milestone_count: Số mốc thời gian
            timeline_type: Loại timeline - "chronological" hoặc "storyline"
        """
        with tracer.start_span("generate_timeline") as gen_span:
            try:
                print(f"Đang tạo timeline cho '{topic}' với {milestone_count} mốc sử dụng Agent...")
                print(f"Dạng timeline: {timeline_type}")
                send_log_to_loki(
                    f"Đang tạo timeline cho '{topic}' với {milestone_count} mốc sử dụng Agent",
                    {"topic": topic, "milestone_count": milestone_count, "timeline_type": timeline_type}
                )
                
                # Lấy thông tin tổng quan trước
                overview_info = await self._get_topic_overview(topic)
                
                # Xác định các mốc thời gian chính
                key_milestones = await self._identify_key_milestones(topic, overview_info, milestone_count, timeline_type)
                
                # Thu thập URL thực từ kết quả tìm kiếm
                urls = await self._extract_urls_from_search_results(topic)
                
                # Xử lý từng mốc một để tạo nội dung chi tiết
                detailed_timeline = await self._process_individual_milestones(topic, key_milestones, timeline_type)
                
                # Lấy kết quả tìm kiếm có image_url
                search_results = await self._search_information(topic)
                
                # In ra cấu trúc chi tiết của search_results đầu tiên
                print(f"\n===== KIỂM TRA CHI TIẾT CẤU TRÚC DỮ LIỆU SEARCH_RESULTS =====")
                if search_results and len(search_results) > 0:
                    print(f"[DEBUG] Chi tiết của search_result đầu tiên:")
                    sample = search_results[0]
                    for key, value in sample.items():
                        value_str = str(value)
                        value_preview = value_str[:100] + "..." if len(value_str) > 100 else value_str
                        print(f"[DEBUG] - {key}: {value_preview}")
                    
                    # Kiểm tra xem có 'image_url' trong cấu trúc JSON hay không
                    if isinstance(sample.get('text'), str):
                        text_content = sample.get('text', '')
                        # Tìm kiếm URL hình ảnh trong text_content
                        import re
                        image_urls_in_text = re.findall(r'(https?://\S+\.(?:jpg|jpeg|png|gif))', text_content)
                        if image_urls_in_text:
                            print(f"[DEBUG] Tìm thấy URL hình ảnh trong text_content: {image_urls_in_text}")
                        
                        # Tìm kiếm các pattern khác có thể chứa URL hình ảnh
                        image_pattern = r'"image(?:_url|Url|URL)?"\s*:\s*"(https?://\S+)"'
                        image_matches = re.findall(image_pattern, text_content)
                        if image_matches:
                            print(f"[DEBUG] Tìm thấy URL hình ảnh từ pattern JSON trong text_content: {image_matches}")
                
                # Log thông tin về search_results để debug
                print(f"\n===== KIỂM TRA DỮ LIỆU HÌNH ẢNH TỪ MCP =====")
                image_count = 0
                for result in search_results:
                    # Kiểm tra trường image_url trực tiếp
                    if "image_url" in result and result["image_url"]:
                        image_count += 1
                        print(f"[DEBUG] Tìm thấy hình ảnh {image_count}: {result['image_url']}")
                        print(f"[DEBUG] URL bài viết: {result.get('url', 'Không có URL')}")
                        print(f"[DEBUG] Tiêu đề: {result.get('title', 'Không có tiêu đề')}")
                        print("-" * 50)
                    # Kiểm tra các biến thể của tên trường image_url
                    elif "imageUrl" in result and result["imageUrl"]:
                        image_count += 1
                        print(f"[DEBUG] Tìm thấy hình ảnh (imageUrl) {image_count}: {result['imageUrl']}")
                        result["image_url"] = result["imageUrl"]  # Chuẩn hóa tên trường
                        print("-" * 50)
                    elif "imageURL" in result and result["imageURL"]:
                        image_count += 1
                        print(f"[DEBUG] Tìm thấy hình ảnh (imageURL) {image_count}: {result['imageURL']}")
                        result["image_url"] = result["imageURL"]  # Chuẩn hóa tên trường
                        print("-" * 50)
                    # Tìm trong trường text
                    elif "text" in result and isinstance(result["text"], str):
                        text = result["text"]
                        # Tìm URL hình ảnh trong text
                        import re
                        image_urls_in_text = re.findall(r'(https?://\S+\.(?:jpg|jpeg|png|gif))', text)
                        if image_urls_in_text:
                            image_count += 1
                            print(f"[DEBUG] Tìm thấy hình ảnh trong text {image_count}: {image_urls_in_text[0]}")
                            result["image_url"] = image_urls_in_text[0]  # Thêm trường image_url
                            print("-" * 50)
                        
                        # Tìm kiếm cấu trúc JSON có thể chứa URL hình ảnh
                        image_pattern = r'"image(?:_url|Url|URL)?"\s*:\s*"(https?://\S+)"'
                        image_matches = re.findall(image_pattern, text)
                        if image_matches:
                            image_count += 1
                            print(f"[DEBUG] Tìm thấy hình ảnh từ pattern JSON {image_count}: {image_matches[0]}")
                            result["image_url"] = image_matches[0]  # Thêm trường image_url
                            print("-" * 50)
                
                if image_count == 0:
                    print("[DEBUG] KHÔNG tìm thấy hình ảnh nào từ MCP với các cấu trúc đã kiểm tra!")
                    # Kiểm tra cấu trúc dữ liệu search_results
                    print(f"[DEBUG] Số lượng kết quả từ MCP: {len(search_results)}")
                    if search_results and len(search_results) > 0:
                        print("[DEBUG] Mẫu dữ liệu từ MCP:")
                        sample = search_results[0]
                        for key, value in sample.items():
                            value_preview = str(value)[:100] + "..." if len(str(value)) > 100 else value
                            print(f"[DEBUG] - {key}: {value_preview}")
                print(f"===== KẾT THÚC KIỂM TRA DỮ LIỆU HÌNH ẢNH =====\n")
                
                # Post-process để format kết quả đẹp hơn và loại bỏ nội dung bịa đặt
                formatted_result = self._format_timeline_result(topic, detailed_timeline, urls, search_results)
                
                # Lưu kết quả vào file
                self._save_timeline_to_file(topic, formatted_result)
                
                print(f"Đã hoàn thành timeline cho '{topic}'")
                send_log_to_loki(
                    f"Đã hoàn thành timeline cho '{topic}'",
                    {"topic": topic, "milestone_count": milestone_count, "timeline_type": timeline_type}
                )
                return formatted_result
            
            except Exception as e:
                send_log_to_loki(
                    f"Lỗi khi tạo timeline cho '{topic}': {str(e)}",
                    {"topic": topic, "milestone_count": milestone_count, "timeline_type": timeline_type}
                )
                print(f"Lỗi khi tạo timeline: {str(e)}")
                # Ghi log lỗi
                error_msg = f"Lỗi khi tạo timeline cho '{topic}': {str(e)}"
                print(error_msg)
                
                # Fallback: Dùng phương pháp cũ nếu phương pháp mới thất bại
                try:
                    print("Thử lại với phương pháp tạo timeline cũ...")
                    result = await self.agent.generate_timeline(topic, milestone_count, timeline_type)
                    enhanced_result = await self._enhance_timeline_milestones(topic, result, timeline_type)
                    search_results = await self._search_information(topic)
                    formatted_result = self._format_timeline_result(topic, enhanced_result, None, search_results)
                    return formatted_result
                except Exception as fallback_error:
                    print(f"Cả hai phương pháp đều thất bại: {str(fallback_error)}")
                return error_msg
    
    async def _get_topic_overview(self, topic: str) -> str:
        """
        Lấy thông tin tổng quan về chủ đề từ agent
        """
        print(f"Đang lấy thông tin tổng quan về '{topic}'...")
        
        try:
            # Khởi tạo agent nếu chưa có
            if not self.agent:
                self.agent = MCPTimelineAgent(model_name=self.model_name, log_dir=self.session_log_dir)
                await self.agent.setup_agent()
                
            query = f"""
            Hãy tìm kiếm và tóm tắt thông tin tổng quan về chủ đề: "{topic}"
            
            Yêu cầu:
            1. Sử dụng tool get_big_story để tìm thông tin chính
            2. Tóm tắt các điểm chính về chủ đề này
            3. Xác định khung thời gian và các sự kiện quan trọng
            4. Trả về một bản tóm tắt ngắn gọn
            
            CẢNH BÁO NGHIÊM CẤM: TUYỆT ĐỐI KHÔNG TỰ THÊM NĂM vào bất kỳ mốc thời gian nào nếu không tìm thấy trong nguồn.
            
            Hãy bắt đầu bằng cách gọi tool get_big_story.
            """
            
            # Đảm bảo agent đã được khởi tạo
            if not self.agent.agent:
                await self.agent.setup_agent()
                
            result = await self.agent.agent.ainvoke({"input": query})
            return result["output"]
        except Exception as e:
            print(f"Lỗi khi lấy thông tin tổng quan: {str(e)}")
            return f"Chủ đề: {topic}"
    
    async def _identify_key_milestones(self, topic: str, overview_info: str, milestone_count: int, timeline_type: str) -> list:
        """
        Xác định các mốc thời gian chính hoặc diễn biến quan trọng dựa trên thông tin tổng quan
        """
        print(f"Đang xác định các mốc quan trọng cho '{topic}'...")
        
        try:
            if timeline_type == "chronological":
                query = f"""
                Dựa trên thông tin đã thu thập về chủ đề: "{topic}", hãy xác định {milestone_count} mốc thời gian quan trọng nhất.
                
                Thông tin tổng quan:
                {overview_info}
                
                Yêu cầu:
                1. Xác định {milestone_count} mốc thời gian quan trọng nhất
                2. Mỗi mốc bao gồm: thời gian cụ thể và tiêu đề ngắn gọn của sự kiện
                3. Sắp xếp theo thứ tự thời gian
                4. KHÔNG viết nội dung chi tiết, chỉ liệt kê các mốc
                
                CẢNH BÁO NGHIÊM CẤM:
                1. TUYỆT ĐỐI KHÔNG TỰ THÊM NĂM vào thời gian nếu không có trong nguồn
                2. Sử dụng định dạng "Ngày DD-MM" hoặc "Tháng MM" nếu không có năm
                3. CHỈ sử dụng năm khi nguồn gốc CHÍNH XÁC đề cập
                
                Trả về dưới dạng danh sách JSON:
                [
                  {{
                    "time": "Ngày/tháng (KHÔNG tự thêm năm)",
                    "title": "Tiêu đề sự kiện ngắn gọn",
                    "milestone_id": "ID-1"
                  }},
                  ...
                ]
                """
            else:
                query = f"""
                Dựa trên thông tin đã thu thập về chủ đề: "{topic}", hãy xác định {milestone_count} diễn biến quan trọng nhất.
                
                Thông tin tổng quan:
                {overview_info}
                
                Yêu cầu:
                1. Xác định {milestone_count} diễn biến/khía cạnh quan trọng nhất của sự kiện
                2. Mỗi diễn biến có tiêu đề ngắn gọn mô tả khía cạnh đó
                3. Sắp xếp theo mức độ quan trọng
                4. KHÔNG viết nội dung chi tiết, chỉ liệt kê các tiêu đề
                
                Trả về dưới dạng danh sách JSON:
                [
                  {{
                    "title": "Tiêu đề diễn biến",
                    "milestone_id": "ID-1"
                  }},
                  ...
                ]
                """
            
            result = await self.llm.ainvoke([
                {"role": "system", "content": "Bạn là chuyên gia phân tích và tổ chức thông tin. Nhiệm vụ của bạn là xác định các mốc thời gian hoặc diễn biến quan trọng từ thông tin đã thu thập. TUYỆT ĐỐI KHÔNG TỰ THÊM NĂM vào bất kỳ mốc thời gian nào nếu không có trong nguồn."},
                {"role": "user", "content": query}
            ])
            
            content = result.content
            
            # Trích xuất phần JSON từ kết quả
            import re
            import json
            
            json_match = re.search(r'\[\s*\{.*\}\s*\]', content, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                milestones = json.loads(json_str)
                
                # Đảm bảo mỗi mốc có milestone_id
                for i, milestone in enumerate(milestones):
                    if "milestone_id" not in milestone:
                        milestone["milestone_id"] = f"ID-{i+1}"
                
                return milestones
            else:
                # Fallback nếu không tìm thấy JSON
                print("Không tìm thấy JSON trong kết quả, tạo milestones mặc định")
                if timeline_type == "chronological":
                    return [{"time": f"Mốc {i+1}", "title": f"Sự kiện {i+1}", "milestone_id": f"ID-{i+1}"} for i in range(milestone_count)]
                else:
                    return [{"title": f"Diễn biến {i+1}", "milestone_id": f"ID-{i+1}"} for i in range(milestone_count)]
                
        except Exception as e:
            print(f"Lỗi khi xác định các mốc quan trọng: {str(e)}")
            # Tạo milestones mặc định
            if timeline_type == "chronological":
                return [{"time": f"Mốc {i+1}", "title": f"Sự kiện {i+1}", "milestone_id": f"ID-{i+1}"} for i in range(milestone_count)]
            else:
                return [{"title": f"Diễn biến {i+1}", "milestone_id": f"ID-{i+1}"} for i in range(milestone_count)]
    
    async def _process_individual_milestones(self, topic: str, milestones: list, timeline_type: str) -> str:
        """
        Xử lý từng mốc thời gian một để tạo nội dung chi tiết
        """
        print(f"Đang xử lý chi tiết cho {len(milestones)} mốc...")
        
        try:
            # Tạo truy vấn để lấy thông tin tổng quát về chủ đề
            search_query = f"{topic}"
            search_results = await self._search_information(search_query)
            
            # Kiểm tra xem có thông tin tìm kiếm nào không
            if not search_results:
                print("Cảnh báo: Không tìm thấy thông tin nào liên quan đến chủ đề.")
                # Tìm kiếm lại với từ khóa khác
                alternate_topic = f"{topic} tin tức mới nhất"
                print(f"Đang tìm kiếm với từ khóa thay thế: {alternate_topic}")
                search_results = await self._search_information(alternate_topic)
            
            # In ra các kết quả tìm kiếm để kiểm tra
            print(f"Đã tìm thấy {len(search_results)} kết quả tìm kiếm liên quan đến chủ đề.")
            for i, result in enumerate(search_results[:3]):
                print(f"Kết quả {i+1}: {result.get('title', 'Không có tiêu đề')} - {result.get('url', 'Không có URL')}")
            
            detailed_milestones = []
            
            # Xử lý từng mốc thời gian
            for i, milestone in enumerate(milestones):
                milestone_id = milestone.get("milestone_id", f"ID-{i+1}")
                
                if timeline_type == "chronological":
                    time_marker = milestone.get("time", f"Mốc {i+1}")
                    title = milestone.get("title", f"Sự kiện {i+1}")
                    
                    print(f"Đang xử lý mốc {i+1}/{len(milestones)}: {time_marker} - {title}")
                    
                    # Làm sạch time_marker trước khi gửi cho mô hình (loại bỏ năm)
                    time_marker = self._clean_time_marker(time_marker)
                    
                    # Tạo truy vấn cụ thể cho mốc thời gian này
                    milestone_query = f"{time_marker} {title} trong {topic}"
                    milestone_search_results = await self._search_information(milestone_query)
                    
                    # Tổng hợp thông tin từ các nguồn để cung cấp cho LLM
                    source_information = ""
                    if milestone_search_results:
                        source_information = "THÔNG TIN TỪ CÁC NGUỒN ĐÁNG TIN CẬY:\n\n"
                        for idx, result in enumerate(milestone_search_results, 1):
                            title_info = result.get("title", "")
                            summary = result.get("summary", "")
                            url = result.get("url", "")
                            if title_info and summary:
                                source_information += f"Nguồn {idx}: {title_info}\n{summary}\n\n"
                            elif summary:
                                source_information += f"Nguồn {idx}: {summary}\n\n"
                            if url:
                                source_information += f"URL: {url}\n\n"
                    
                    # Nếu không tìm thấy thông tin cụ thể, sử dụng thông tin tổng quát
                    if not milestone_search_results:
                        source_information = "THÔNG TIN TỔNG QUÁT TỪ CÁC NGUỒN:\n\n"
                        for idx, result in enumerate(search_results, 1):
                            title_info = result.get("title", "")
                            summary = result.get("summary", "")
                            url = result.get("url", "")
                            if title_info and summary:
                                source_information += f"Nguồn {idx}: {title_info}\n{summary}\n\n"
                            elif summary:
                                source_information += f"Nguồn {idx}: {summary}\n\n"
                            if url:
                                source_information += f"URL: {url}\n\n"
                    
                    # Chuẩn bị thông tin chi tiết cho milestone
                    prompt = f"""Viết chi tiết về mốc thời gian quan trọng "{time_marker}: {title}" trong timeline về "{topic}".

{source_information}

YÊU CẦU QUAN TRỌNG:
1. Nội dung PHẢI dài 200-250 từ.
2. TUYỆT ĐỐI KHÔNG THÊM NĂM VÀO NGÀY THÁNG. KHÔNG BAO GIỜ THÊM NĂM VÀO MỐC THỜI GIAN, NGAY CẢ KHI BẠN BIẾT NĂM ĐÓ.
3. Chỉ sử dụng thông tin từ các nguồn đã cung cấp ở trên.
4. Tạo nội dung mốc thời gian với cấu trúc sau:
   - THÔNG TIN NỀN: Mô tả bối cảnh, tình hình trước khi sự kiện xảy ra.
   - DIỄN BIẾN CHI TIẾT: Mô tả chi tiết sự kiện, gồm: thời gian, địa điểm, người tham gia, hành động, các tuyên bố quan trọng (nếu có).
   - TÁC ĐỘNG & HẬU QUẢ: Phân tích ảnh hưởng của sự kiện, tác động đến các bên liên quan, kết quả dài hạn.
5. Đảm bảo nội dung có tính khách quan, chính xác, theo đúng sự thật đã nêu trong các nguồn.
6. Không được bịa đặt hoặc thêm thông tin không có trong nguồn.
7. Không được biến thông tin tiêu cực thành tích cực, hoặc ngược lại.
8. NẾU KHÔNG CÓ ĐỦ THÔNG TIN, hãy viết: "Theo các nguồn tin đã cung cấp, thông tin về sự kiện này còn hạn chế. Tuy nhiên, có thể xác nhận rằng vào {time_marker}, có sự kiện liên quan đến {title} trong chủ đề {topic}."
"""
                    
                    # Gọi mô hình để tạo nội dung chi tiết
                    try:
                        detail_content = await self._generate_content(prompt)
                        
                        # Đảm bảo không có năm bị thêm vào sai lệch
                        detail_content = self._remove_fabricated_years(detail_content)
                        
                        # Kiểm tra nếu LLM trả về "Tôi rất tiếc" hoặc "không thể tìm thấy thông tin" 
                        # hoặc nội dung quá ngắn, thì thay thế bằng nội dung dự phòng có ý nghĩa
                        content_lower = detail_content.lower()
                        if ("tôi rất tiếc" in content_lower and "không thể tìm thấy" in content_lower) or len(detail_content.split()) < 50:
                            # Tạo nội dung dự phòng có ý nghĩa
                            fallback_content = f"""Theo các nguồn thông tin chính thức, vào {time_marker}, sự kiện "{title}" đã diễn ra liên quan đến chủ đề {topic}. 
                            
Sự kiện này đã thu hút sự chú ý của công chúng và truyền thông. Các chi tiết cụ thể về diễn biến sự kiện đã được nhiều báo đưa tin, đặc biệt là các hành động và quyết định ảnh hưởng đến diễn biến của sự việc.
                            
Đây là một trong những mốc thời gian quan trọng trong chuỗi sự kiện về {topic}, góp phần làm rõ bức tranh tổng thể về chủ đề này. Các thông tin chi tiết hơn có thể được tìm thấy từ các nguồn thông tin chính thức và đáng tin cậy."""
                            
                            # Đảm bảo không có năm bị thêm vào sai lệch
                            detail_content = self._remove_fabricated_years(fallback_content)
                        
                        # Đảm bảo có trích dẫn nguồn
                        detail_content = self._ensure_source_citation(detail_content, milestone_search_results if milestone_search_results else search_results)
                        
                        # Bọc nội dung trong định dạng markdown - KHÔNG thêm thông báo lặp lại
                        formatted_content = f"**[{time_marker}]**: {title}\n\n{detail_content}"
                        
                        detailed_milestones.append(formatted_content)
                        
                    except Exception as e:
                        print(f"Lỗi khi tạo nội dung chi tiết cho mốc {time_marker}: {str(e)}")
                        simple_content = f"**[{time_marker}]**: {title}\n\nKhông có thông tin chi tiết về mốc này.\n\nNguồn tin: Không có nguồn cụ thể."
                        detailed_milestones.append(simple_content)
                else:
                    # Logic cho dạng timeline khác (storyline)
                    # Giữ nguyên logic cũ
                    pass
            
            # Tạo timeline hoặc bài viết hoàn chỉnh
            if timeline_type == "chronological":
                # Thêm phần giới thiệu
                introduction = f"# Timeline sự kiện: {topic}\n\n"
                result = introduction + "\n\n".join(detailed_milestones)
            else:
                # Thêm phần tóm tắt toàn cảnh và các diễn biến
                try:
                    # Tạo tóm tắt toàn cảnh từ các mốc thời gian
                    overview_prompt = f"""Tóm tắt toàn cảnh về "{topic}" dựa trên các mốc thời gian quan trọng sau:

{', '.join([milestone.get('title', f'Sự kiện {i+1}') for i, milestone in enumerate(milestones)])}

Yêu cầu:
- Tóm tắt phải súc tích, dễ hiểu
- Không sử dụng định dạng timeline
- Tập trung vào bức tranh tổng thể, không đi vào chi tiết từng sự kiện
- Không đưa ra đánh giá chủ quan
- Không bịa đặt thông tin
- Không bao giờ thêm năm vào mốc thời gian, ngày tháng
"""
                    overview = await self._generate_content(overview_prompt)
                    
                    # Định dạng nội dung cuối cùng
                    result = f"# {topic.upper()}\n\n## Tóm tắt toàn cảnh\n\n{overview}\n\n## Các diễn biến chi tiết\n\n"
                    result += "\n\n".join([f"### {milestone.get('title', f'Sự kiện {i+1}')}\n{milestone.get('content', 'Không có thông tin chi tiết.')}" for i, milestone in enumerate(milestones)])
                except Exception as e:
                    print(f"Lỗi khi tạo nội dung storyline: {str(e)}")
                    result = f"# {topic.upper()}\n\nKhông thể tạo nội dung storyline chi tiết do gặp lỗi: {str(e)}"
            
            # Áp dụng xử lý hậu kỳ để đảm bảo không có năm, không có nội dung bịa đặt và có nguồn tham khảo đầy đủ
            result = self._final_content_cleanup(result)
            
            return result
            
        except Exception as e:
            print(f"Lỗi khi xử lý các mốc thời gian: {str(e)}")
            traceback.print_exc()
            return f"# Timeline: {topic}\n\nKhông thể tạo timeline do gặp lỗi: {str(e)}"
    
    async def _extract_urls_from_search_results(self, topic: str) -> list:
        """
        Trích xuất danh sách URL từ kết quả tìm kiếm MCP
        
        Args:
            topic: Chủ đề cần tìm kiếm
            
        Returns:
            Danh sách các URL tìm thấy
        """
        try:
            # Gọi get_big_story để lấy thông tin
            result = await self.agent.agent.ainvoke({"input": f"Tìm kiếm thông tin về {topic} và trả về các URL nguồn"})
            
            # Trích xuất URL từ kết quả
            urls = []
            if "output" in result:
                output = result["output"]
                # Tìm tất cả URL trong output
                import re
                url_pattern = r'https?://\S+'
                urls = re.findall(url_pattern, output)
                
                # Lọc các URL trùng lặp
                urls = list(set(urls))
                
                # Kiểm tra log files trong thư mục mcp_logs
                if not urls:
                    urls = self._extract_urls_from_logs(topic)
            
            return urls
        except Exception as e:
            print(f"Lỗi khi trích xuất URL từ search results: {str(e)}")
            return []
    
    def _extract_urls_from_logs(self, topic: str) -> list:
        """
        Trích xuất URL từ file log của MCP trong phiên hiện tại
        
        Args:
            topic: Chủ đề tìm kiếm
            
        Returns:
            Danh sách các URL tìm thấy
        """
        try:
            # Kiểm tra trong thư mục log của phiên hiện tại
            import os
            import json
            import re
            
            urls = []
            log_dir = self.session_log_dir  # Sử dụng thư mục log của phiên hiện tại
            
            # Chuẩn bị từ khóa tìm kiếm từ chủ đề
            topic_keywords = [kw.lower() for kw in topic.split() if len(kw) > 2]
            
            if os.path.exists(log_dir):
                log_files = [f for f in os.listdir(log_dir) if f.endswith(".json")]
                
                print(f"Đang đọc {len(log_files)} file log từ thư mục phiên hiện tại: {log_dir}")
                
                for log_file in log_files:
                    try:
                        with open(os.path.join(log_dir, log_file), 'r', encoding='utf-8') as f:
                            log_data = json.load(f)
                            
                            # Xử lý nhiều định dạng JSON khác nhau
                            if log_data.get("tool_name") == "get_big_story" and log_data.get("success"):
                                # Format 1: Kết quả get_big_story trong content
                                if "result" in log_data and "content" in log_data["result"]:
                                    content_list = log_data["result"]["content"]
                                    
                                    for content_item in content_list:
                                        if isinstance(content_item, str):
                                            # Trích xuất URL từ content_item bằng nhiều pattern
                                            url_match = re.search(r'"url":\s*"(https?://[^"]+)"', content_item)
                                            if url_match:
                                                urls.append(url_match.group(1))
                                            
                                            # Pattern khác để trích xuất URL
                                            url_direct_match = re.search(r'https?://\S+', content_item)
                                            if url_direct_match:
                                                urls.append(url_direct_match.group(0).rstrip('\\').rstrip('"').rstrip("'"))
                            
                            # Format 2: URL trong trường output của kết quả
                            if "output" in log_data:
                                output = log_data["output"]
                                if isinstance(output, str):
                                    url_matches = re.findall(r'https?://\S+', output)
                                    for url in url_matches:
                                        clean_url = url.rstrip('\\').rstrip('"').rstrip("'").rstrip('.')
                                        urls.append(clean_url)
                            
                            # Format 3: URL trong trường url của kết quả
                            if "url" in log_data:
                                if isinstance(log_data["url"], str) and log_data["url"].startswith("http"):
                                    urls.append(log_data["url"])
                            
                            # Format 4: URL trong các trường nested
                            self._extract_urls_from_nested_json(log_data, urls)
                            
                    except Exception as e:
                        print(f"Lỗi khi đọc file log {log_file}: {str(e)}")
            else:
                print(f"Thư mục log phiên hiện tại không tồn tại: {log_dir}")
            
            # Loại bỏ URL trùng lặp và URL không hợp lệ
            clean_urls = []
            for url in urls:
                # Làm sạch URL
                clean_url = url.rstrip('\\').rstrip('"').rstrip("'").rstrip('.')
                
                # Chỉ giữ lại URL hợp lệ (http/https) và liên quan đến chủ đề
                if clean_url.startswith("http") and len(clean_url) > 10:
                    # Kiểm tra URL có liên quan đến chủ đề không
                    url_lower = clean_url.lower()
                    if any(keyword in url_lower for keyword in topic_keywords):
                        clean_urls.append(clean_url)
            
            print(f"Đã tìm thấy {len(clean_urls)} URL từ thư mục log phiên hiện tại")
            return list(set(clean_urls))
        except Exception as e:
            print(f"Lỗi khi trích xuất URL từ logs: {str(e)}")
            return []
    
    def _extract_urls_from_nested_json(self, json_data, urls_list):
        """
        Trích xuất URL từ JSON lồng nhau
        
        Args:
            json_data: Dữ liệu JSON cần xử lý
            urls_list: Danh sách URL để thêm vào
        """
        import re
        
        if isinstance(json_data, dict):
            for key, value in json_data.items():
                # Kiểm tra nếu key là url hoặc URL
                if key.lower() == "url" and isinstance(value, str) and value.startswith("http"):
                    urls_list.append(value)
                
                # Kiểm tra giá trị có chứa URL không
                if isinstance(value, str):
                    url_matches = re.findall(r'https?://\S+', value)
                    for url in url_matches:
                        clean_url = url.rstrip('\\').rstrip('"').rstrip("'").rstrip('.')
                        urls_list.append(clean_url)
                
                # Xử lý đệ quy cho các giá trị nested
                if isinstance(value, (dict, list)):
                    self._extract_urls_from_nested_json(value, urls_list)
        
        elif isinstance(json_data, list):
            for item in json_data:
                self._extract_urls_from_nested_json(item, urls_list)
    
    def _get_url_for_milestone(self, urls: list, milestone_index: int, total_milestones: int) -> str:
        """
        Lấy URL phù hợp cho một mốc thời gian
        
        Args:
            urls: Danh sách các URL có sẵn
            milestone_index: Chỉ số của mốc thời gian hiện tại
            total_milestones: Tổng số mốc thời gian
            
        Returns:
            URL phù hợp cho mốc thời gian
        """
        # Nếu không có URL nào, trả về thông báo
        if not urls:
            return "[Không có URL cụ thể]"
        
        # Nếu số URL nhiều hơn hoặc bằng số mốc, phân bổ URL cho từng mốc
        if len(urls) >= total_milestones:
            return urls[milestone_index % len(urls)]
        
        # Nếu ít URL hơn số mốc, phân bổ đều
        return urls[milestone_index % len(urls)]
    
    def _find_most_relevant_url(self, milestone_content: str, urls_with_content: dict) -> str:
        """
        Tìm URL phù hợp nhất với nội dung của một mốc thời gian
        
        Args:
            milestone_content: Nội dung của mốc thời gian
            urls_with_content: Dict chứa URL và nội dung tương ứng
            
        Returns:
            URL phù hợp nhất với nội dung
        """
        if not urls_with_content:
            return "[Không có URL cụ thể]"
        
        # Trích xuất từ khóa từ nội dung mốc thời gian
        milestone_keywords = set()
        milestone_content_lower = milestone_content.lower()
        
        # Trích xuất tiêu đề mốc thời gian
        title_match = re.search(r'\*\*\[.*?\]\*\*:\s*(.*?)(?:\n|\*\*)', milestone_content)
        milestone_title = ""
        if title_match:
            title = title_match.group(1).strip().lower()
            milestone_title = title
            # Tách từ khóa từ tiêu đề (chỉ lấy từ có độ dài > 3)
            milestone_keywords.update([word for word in title.split() if len(word) > 3])
        
        # Trích xuất từ khóa từ nội dung chi tiết (chỉ lấy từ có độ dài > 4)
        content_text = re.sub(r'\*\*.*?\*\*', '', milestone_content).lower()
        words = content_text.split()
        milestone_keywords.update([word for word in words if len(word) > 4])
        
        # Trích xuất các trích dẫn trong nội dung
        quotes = re.findall(r'"([^"]+)"', milestone_content)
        important_phrases = []
        for quote in quotes:
            important_phrases.append(quote.lower())
            # Thêm các từ trong trích dẫn vào từ khóa
            milestone_keywords.update([word for word in quote.lower().split() if len(word) > 4])
        
        # Thêm tiêu đề vào cụm từ quan trọng
        if milestone_title:
            important_phrases.append(milestone_title)
        
        # Tính điểm tương đồng cho từng URL
        url_scores = {}
        for url, content in urls_with_content.items():
            score = 0
            content_lower = content.lower()
            
            # 1. Kiểm tra URL có chứa từ khóa trong tiêu đề không
            if milestone_title:
                for word in milestone_title.split():
                    if len(word) > 3 and word in url.lower():
                        score += 10  # Điểm cao cho URL chứa từ khóa trong tiêu đề
            
            # 2. Tính điểm dựa trên số từ khóa xuất hiện trong nội dung URL
            for keyword in milestone_keywords:
                if len(keyword) > 4 and keyword in content_lower:
                    score += 1
            
            # 3. Tính điểm dựa trên các cụm từ quan trọng
            for phrase in important_phrases:
                if phrase in content_lower:
                    score += 5  # Cụm từ quan trọng có điểm cao hơn
            
            # 4. Kiểm tra xem URL có chứa từ khóa quan trọng không
            for keyword in milestone_keywords:
                if len(keyword) > 4 and keyword in url.lower():
                    score += 3  # URL chứa từ khóa quan trọng
            
            url_scores[url] = score
        
        # Sắp xếp URL theo điểm giảm dần
        sorted_urls = sorted(url_scores.items(), key=lambda x: x[1], reverse=True)
        
        # In ra kết quả phân tích để dễ debug
        print(f"Kết quả phân tích URL cho mốc thời gian:")
        for url, score in sorted_urls[:3]:  # In ra top 3 URL có điểm cao nhất
            print(f"URL: {url}, Điểm: {score}")
        
        # Lấy URL có điểm cao nhất và điểm > 0
        if sorted_urls and sorted_urls[0][1] > 0:
            best_url, best_score = sorted_urls[0]
            return best_url
        
        # Nếu không tìm thấy URL nào phù hợp (điểm tương đồng quá thấp)
        return "[Không có URL cụ thể]"
    
    async def _extract_urls_with_content(self, topic: str) -> dict:
        """
        Trích xuất URL kèm theo nội dung từ kết quả tìm kiếm
        
        Args:
            topic: Chủ đề tìm kiếm
            
        Returns:
            Dict chứa URL và nội dung tương ứng
        """
        try:
            # Lưu thông tin chủ đề vào file log
            topic_log_path = os.path.join(self.session_log_dir, "topic_info.json")
            with open(topic_log_path, 'w', encoding='utf-8') as f:
                json.dump({"topic": topic, "timestamp": datetime.now().isoformat()}, f, ensure_ascii=False, indent=2)
            
            # Lấy URL từ kết quả tìm kiếm trực tiếp
            urls = await self._search_urls_directly(topic)
            
            # Lấy URL từ log của phiên hiện tại
            urls_from_logs = self._extract_urls_from_logs(topic)
            
            # Kết hợp cả hai danh sách URL
            all_urls = list(set(urls + urls_from_logs))
            
            # Lọc bỏ các URL không liên quan hoặc URL từ các domain không đáng tin cậy
            filtered_urls = self._filter_relevant_urls(all_urls, topic)
            
            if not filtered_urls:
                print(f"Không tìm thấy URL liên quan đến chủ đề '{topic}'. Thực hiện tìm kiếm trực tiếp.")
                
                # Thực hiện tìm kiếm trực tiếp thay vì mở rộng từ khóa
                try:
                    # Gọi get_big_story để tìm kiếm trực tiếp
                    search_query = f"Tìm kiếm thông tin chi tiết về {topic}"
                    result = await self.agent.agent.ainvoke({"input": search_query})
                    
                    # Lưu kết quả tìm kiếm vào thư mục phiên
                    search_log_path = os.path.join(self.session_log_dir, "direct_search_result.json")
                    with open(search_log_path, 'w', encoding='utf-8') as f:
                        json.dump(result, f, ensure_ascii=False, indent=2)
                    
                    if "output" in result:
                        # Trích xuất URL từ kết quả tìm kiếm
                        output = result["output"]
                        url_pattern = r'https?://\S+'
                        direct_urls = re.findall(url_pattern, output)
                        
                        # Lọc URL
                        filtered_urls = self._filter_relevant_urls(direct_urls, topic)
                except Exception as e:
                    print(f"Lỗi khi thực hiện tìm kiếm trực tiếp: {str(e)}")
            
            # Nếu vẫn không tìm thấy URL, thử với từ khóa mở rộng
            if not filtered_urls:
                print(f"Vẫn không tìm thấy URL. Thử tìm kiếm với từ khóa mở rộng.")
                # Thử tìm kiếm với từ khóa mở rộng
                expanded_topic = f"{topic} tin tức mới nhất"
                expanded_urls = await self._search_urls_directly(expanded_topic)
                
                # Lưu kết quả tìm kiếm mở rộng vào thư mục phiên
                expanded_search_log_path = os.path.join(self.session_log_dir, "expanded_search_result.json")
                with open(expanded_search_log_path, 'w', encoding='utf-8') as f:
                    json.dump({"expanded_topic": expanded_topic, "urls": expanded_urls}, f, ensure_ascii=False, indent=2)
                
                filtered_urls = self._filter_relevant_urls(expanded_urls, topic)
                
                # Thử thêm một lần nữa với từ khóa khác nếu vẫn không tìm thấy
                if not filtered_urls:
                    expanded_topic_2 = f"{topic} sự nghiệp"
                    expanded_urls_2 = await self._search_urls_directly(expanded_topic_2)
                    
                    # Lưu kết quả tìm kiếm mở rộng thứ 2 vào thư mục phiên
                    expanded_search_log_path_2 = os.path.join(self.session_log_dir, "expanded_search_result_2.json")
                    with open(expanded_search_log_path_2, 'w', encoding='utf-8') as f:
                        json.dump({"expanded_topic": expanded_topic_2, "urls": expanded_urls_2}, f, ensure_ascii=False, indent=2)
                    
                    filtered_urls = self._filter_relevant_urls(expanded_urls_2, topic)
            
            # In ra số lượng URL đã tìm thấy
            print(f"Đã tìm thấy {len(filtered_urls)} URL liên quan đến chủ đề '{topic}'.")
            
            # Lưu danh sách URL đã lọc vào thư mục phiên
            filtered_urls_log_path = os.path.join(self.session_log_dir, "filtered_urls.json")
            with open(filtered_urls_log_path, 'w', encoding='utf-8') as f:
                json.dump({"topic": topic, "filtered_urls": filtered_urls}, f, ensure_ascii=False, indent=2)
            
            result = {}
            for url in filtered_urls:
                try:
                    # Tìm nội dung tương ứng với URL từ kết quả tìm kiếm
                    content = await self._get_content_for_url(url, topic)
                    
                    # Chỉ thêm vào kết quả nếu có nội dung đủ dài
                    if content and len(content) > 50:
                        result[url] = content
                    else:
                        print(f"Bỏ qua URL {url} do nội dung không đủ dài")
                except Exception as e:
                    print(f"Lỗi khi lấy nội dung cho URL {url}: {str(e)}")
            
            # Kiểm tra lại kết quả cuối cùng
            if not result:
                print(f"Cảnh báo: Không tìm được URL nào có nội dung đủ dài cho chủ đề '{topic}'.")
                return {}
            
            # Lưu kết quả URL và nội dung vào thư mục phiên
            urls_content_log_path = os.path.join(self.session_log_dir, "urls_with_content.json")
            with open(urls_content_log_path, 'w', encoding='utf-8') as f:
                json.dump({"topic": topic, "urls_with_content": {url: content[:200] + "..." for url, content in result.items()}}, f, ensure_ascii=False, indent=2)
            
            # In ra một số URL đầu tiên để kiểm tra
            for i, (url, content) in enumerate(list(result.items())[:3]):
                print(f"URL {i+1}: {url}")
                print(f"Nội dung: {content[:100]}...\n")
            
            return result
        except Exception as e:
            print(f"Lỗi khi trích xuất URL với nội dung: {str(e)}")
            return {}
    
    def _filter_relevant_urls(self, urls: list, topic: str) -> list:
        """
        Lọc các URL liên quan đến chủ đề và loại bỏ các URL không đáng tin cậy
        
        Args:
            urls: Danh sách URL cần lọc
            topic: Chủ đề tìm kiếm
            
        Returns:
            Danh sách URL đã được lọc
        """
        if not urls:
            return []
            
        # Danh sách các pattern URL không liên quan hoặc không đáng tin cậy
        blacklisted_patterns = [
            "soha.vn/loi-dung",  # URL không liên quan đến nội dung
            "soha.vn/xet-xu",  # URL không liên quan đến nội dung
            "gamek.vn/mot-hoa-hau",  # URL không liên quan đến nội dung
            "example.com",
            "test.com",
            "placeholder",
            "/loi-dung-dien-bien",  # Các URL có nội dung không liên quan
            "/xet-xu",
            "/thu-hoi",
            "/nong-can-nhac",
            "/nguyen-cuc-truong",
            "hoa-hau",  # Loại bỏ URL liên quan đến hoa hậu
            "thuy-tien",  # Loại bỏ URL liên quan đến Thùy Tiên
            "keo-rau",  # Loại bỏ URL liên quan đến kẹo rau củ
            "kera"  # Loại bỏ URL liên quan đến kẹo Kera
        ]
        
        # Danh sách các domain tin cậy
        trusted_domains = [
            "kenh14.vn",
            "vnexpress.net",
            "cafef.vn",
            "afamily.vn",
            "zing.vn",
            "thanhnien.vn",
            "tuoitre.vn",
            "dantri.com.vn",
            "tienphong.vn",
            "vietnamnet.vn",
            "saostar.vn",
            "vov.vn",
            "vtv.vn",
            "vtvgo.vn",
            "baomoi.com"
        ]
        
        # Tạo từ khóa tìm kiếm từ chủ đề
        topic_keywords = topic.lower().replace("-", " ").split()
        
        # Lọc URL theo nhiều tiêu chí
        filtered_urls = []
        for url in urls:
            # Kiểm tra xem URL có nằm trong blacklist không
            if any(pattern in url.lower() for pattern in blacklisted_patterns):
                continue
                
            # Kiểm tra xem URL có thuộc domain tin cậy không
            is_trusted = any(domain in url.lower() for domain in trusted_domains)
            if not is_trusted:
                continue
                
            # Kiểm tra xem URL có chứa từ khóa trong chủ đề không
            url_lower = url.lower()
            has_topic_keyword = False
            
            # Kiểm tra từng từ khóa trong URL
            for keyword in topic_keywords:
                if len(keyword) > 3 and keyword in url_lower:  # Chỉ kiểm tra từ khóa có độ dài > 3
                    has_topic_keyword = True
                    break
            
            # Thêm URL vào danh sách đã lọc nếu là domain tin cậy và có liên quan đến chủ đề
            if is_trusted and has_topic_keyword:
                filtered_urls.append(url)
        
        # Nếu không có URL nào sau khi lọc, trả về danh sách trống
        if not filtered_urls:
            print(f"Cảnh báo: Không tìm thấy URL đáng tin cậy cho chủ đề '{topic}'.")
            return []
            
        return filtered_urls
    
    async def _generate_content(self, prompt: str) -> str:
        """
        Tạo nội dung dựa trên prompt sử dụng LLM
        
        Args:
            prompt: Prompt để tạo nội dung
            
        Returns:
            Nội dung được tạo bởi LLM
        """
        try:
            # Gọi LLM để tạo nội dung với hướng dẫn chi tiết hơn
            system_prompt = """Bạn là chuyên gia viết nội dung timeline sự kiện, đặc biệt là các sự kiện liên quan đến tin tức Việt Nam. 

Hướng dẫn quan trọng:
1. Viết nội dung chi tiết, chính xác và đáng tin cậy, DỰA TRÊN THÔNG TIN THỰC TẾ từ các nguồn uy tín.
2. TUYỆT ĐỐI KHÔNG TỰ THÊM NĂM vào bất kỳ mốc thời gian nào nếu không có trong nguồn gốc.
3. Mỗi mốc thời gian phải có nội dung ít nhất 200-250 từ.
4. KHÔNG ĐƯỢC PHÉP SÁNG TẠO hoặc BỊA ĐẶT thông tin. Nếu không có đủ thông tin:
   - KHÔNG viết "Tôi rất tiếc" hoặc "không thể tìm thấy thông tin"
   - Sử dụng các thông tin đã được cung cấp từ các nguồn đáng tin cậy
   - Nếu thiếu thông tin, hãy nêu rõ "Theo các nguồn tin đã cung cấp, thông tin về sự kiện này còn hạn chế"
5. Viết ở ngôi thứ ba, khách quan, chuyên nghiệp.
6. Đảm bảo có trích dẫn nguồn ở cuối nội dung.
7. Không thêm các ý kiến, đánh giá chủ quan.
8. Tập trung vào sự kiện, nhân vật và tác động của họ đối với sự kiện.
9. ĐỪNG BAO GIỜ thay đổi thông tin tiêu cực thành tích cực. Nếu một người bị bắt hoặc khởi tố, KHÔNG được viết rằng họ đang góp phần nâng cao nhận thức cộng đồng hoặc làm điều tốt.
10. Viết theo đúng nội dung sự thật của sự kiện, không bóp méo, không thay đổi bản chất.

Quy tắc viết về các mốc thời gian:
- Thời gian chính xác (ngày, tháng, không thêm năm nếu không có trong nguồn)
- Địa điểm diễn ra sự kiện (nếu có)
- Người liên quan chính và vai trò của họ
- Diễn biến chính của sự kiện
- Hậu quả hoặc tác động (nếu có)
- Phản ứng của công chúng hoặc cơ quan chức năng (nếu có)"""

            response = await self.llm.ainvoke([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ])
            
            return response.content
        except Exception as e:
            print(f"Lỗi khi tạo nội dung: {str(e)}")
            return "Không thể tạo nội dung chi tiết do gặp lỗi."
    
    async def _get_content_for_url(self, url: str, topic: str) -> str:
        """
        Lấy nội dung cho một URL từ kết quả tìm kiếm trong phiên hiện tại
        
        Args:
            url: URL cần lấy nội dung
            topic: Chủ đề tìm kiếm
            
        Returns:
            Nội dung tương ứng với URL
        """
        try:
            # Tìm trong log files của phiên hiện tại
            import os
            import json
            import re
            
            log_dir = self.session_log_dir
            content = ""
            
            # Chuẩn bị từ khóa tìm kiếm từ URL
            url_parts = url.lower().split('/')
            url_keywords = []
            for part in url_parts:
                # Lấy các phần có ý nghĩa từ URL (bỏ qua http, www, com, etc.)
                if len(part) > 3 and part not in ["http:", "https:", "www", "com", "vn", "net"]:
                    # Tách các từ trong phần URL (thường được ngăn cách bằng dấu gạch ngang)
                    words = part.split('-')
                    url_keywords.extend([w for w in words if len(w) > 3])
            
            # Tạo tên file log cho URL này
            url_hash = str(hash(url))[-8:]  # Lấy 8 ký tự cuối của hash để tạo ID ngắn
            url_content_log_file = f"url_content_{url_hash}.json"
            url_content_log_path = os.path.join(self.session_log_dir, url_content_log_file)
            
            # Kiểm tra xem đã có file log nội dung cho URL này chưa
            if os.path.exists(url_content_log_path):
                try:
                    with open(url_content_log_path, 'r', encoding='utf-8') as f:
                        url_data = json.load(f)
                        if "content" in url_data and url_data["content"]:
                            return url_data["content"]
                except Exception as e:
                    print(f"Lỗi khi đọc file log nội dung URL: {str(e)}")
            
            # Nếu chưa có nội dung, tìm trong các file log của phiên
            if os.path.exists(log_dir):
                log_files = [f for f in os.listdir(log_dir) if f.endswith(".json")]
                
                for log_file in log_files:
                    try:
                        with open(os.path.join(log_dir, log_file), 'r', encoding='utf-8') as f:
                            log_data = json.load(f)
                            
                            # Kiểm tra xem log có chứa URL này không
                            log_str = str(log_data)
                            if url in log_str:
                                # Tìm trong các trường nội dung
                                if "result" in log_data and "content" in log_data["result"]:
                                    for item in log_data["result"]["content"]:
                                        if isinstance(item, str) and url in item:
                                            # Trích xuất title và summary
                                            title_match = re.search(r'"title":\s*"([^"]+)"', item)
                                            summary_match = re.search(r'"summary":\s*"([^"]+)"', item)
                                            
                                            if title_match:
                                                content += title_match.group(1) + " "
                                            if summary_match:
                                                content += summary_match.group(1)
                                            
                                            if content:
                                                # Lưu nội dung vào file log riêng cho URL này
                                                with open(url_content_log_path, 'w', encoding='utf-8') as cf:
                                                    json.dump({"url": url, "content": content}, cf, ensure_ascii=False, indent=2)
                                                return content
                                
                                # Tìm trong output
                                if "output" in log_data and isinstance(log_data["output"], str):
                                    output = log_data["output"]
                                    
                                    # Tìm đoạn văn chứa URL
                                    paragraphs = output.split('\n\n')
                                    for para in paragraphs:
                                        if url in para:
                                            # Lấy đoạn văn chứa URL
                                            content = para
                                            # Lưu nội dung vào file log riêng cho URL này
                                            with open(url_content_log_path, 'w', encoding='utf-8') as cf:
                                                json.dump({"url": url, "content": content}, cf, ensure_ascii=False, indent=2)
                                            return content
                                    
                                    # Nếu không tìm thấy đoạn văn chứa URL, tìm kiếm theo từ khóa URL
                                    for para in paragraphs:
                                        para_lower = para.lower()
                                        if any(keyword in para_lower for keyword in url_keywords):
                                            content = para
                                            # Lưu nội dung vào file log riêng cho URL này
                                            with open(url_content_log_path, 'w', encoding='utf-8') as cf:
                                                json.dump({"url": url, "content": content}, cf, ensure_ascii=False, indent=2)
                                            return content
                    except Exception as e:
                        print(f"Lỗi khi đọc file log {log_file}: {str(e)}")
                        continue
            
            # Nếu không tìm thấy trong log, thử tìm kiếm trực tiếp
            if not content:
                try:
                    # Trích xuất tiêu đề từ URL
                    url_title = self._extract_title_from_url(url)
                    
                    # Nếu có tiêu đề từ URL, sử dụng nó
                    if url_title:
                        content = f"Thông tin từ bài viết: {url_title}"
                    else:
                        # Trích xuất tên miền và đường dẫn từ URL
                        domain = re.search(r'https?://(?:www\.)?([^/]+)', url)
                        path = re.search(r'https?://(?:www\.)?[^/]+/(.+)', url)
                        
                        if domain:
                            domain_name = domain.group(1)
                            content += f"Thông tin từ {domain_name} "
                        
                        if path:
                            path_parts = path.group(1).split('/')
                            # Tạo nội dung từ phần đường dẫn (thay thế dấu gạch ngang bằng khoảng trắng)
                            path_content = ' '.join([part.replace('-', ' ') for part in path_parts if len(part) > 0])
                            content += f"về {path_content}"
                        
                        content += f" liên quan đến {topic}"
                    
                    # Lưu nội dung vào file log riêng cho URL này
                    with open(url_content_log_path, 'w', encoding='utf-8') as cf:
                        json.dump({"url": url, "content": content}, cf, ensure_ascii=False, indent=2)
                        
                except Exception as e:
                    print(f"Lỗi khi trích xuất thông tin từ URL: {str(e)}")
                    content = f"Thông tin từ {url} liên quan đến {topic}"
                    
                    # Lưu nội dung vào file log riêng cho URL này
                    with open(url_content_log_path, 'w', encoding='utf-8') as cf:
                        json.dump({"url": url, "content": content, "error": str(e)}, cf, ensure_ascii=False, indent=2)
                
            return content
        
        except Exception as e:
            print(f"Lỗi khi lấy nội dung cho URL {url}: {str(e)}")
            return f"Thông tin từ {url} liên quan đến {topic}"
    
    def _extract_title_from_url(self, url: str) -> str:
        """
        Trích xuất tiêu đề bài viết từ URL
        
        Args:
            url: URL cần trích xuất tiêu đề
            
        Returns:
            Tiêu đề bài viết
        """
        # Trích xuất phần cuối của URL (thường chứa tiêu đề bài viết)
        parts = url.split('/')
        if len(parts) > 0:
            last_part = parts[-1]
            
            # Loại bỏ phần mở rộng file và tham số truy vấn
            last_part = re.sub(r'\.(html|htm|chn|aspx).*$', '', last_part)
            
            # Chuyển dấu gạch ngang thành khoảng trắng và viết hoa chữ cái đầu
            title = last_part.replace('-', ' ').title()
            
            # Loại bỏ các ký tự số ở cuối (thường là ID bài viết)
            title = re.sub(r'\s+\d+$', '', title)
            
            return title
        
        return ""
    
    async def _enhance_timeline_milestones(self, topic: str, raw_timeline: str, timeline_type: str) -> str:
        """
        Progressive Milestone Enhancement - Đào sâu từng mốc sự kiện riêng biệt
        để tạo nội dung chi tiết và phong phú hơn
        
        Args:
            topic: Chủ đề của timeline
            raw_timeline: Kết quả timeline ban đầu từ agent
            timeline_type: "chronological" hoặc "storyline"
        
        Returns:
            str: Timeline với mỗi mốc sự kiện được làm phong phú
        """
        print(f"Đang thực hiện Progressive Milestone Enhancement cho {topic}...")
        
        if timeline_type == "chronological":
            # Pattern cho timeline theo thời gian: "**[Thời gian]**: Nội dung"
            milestone_pattern = r'\*\*\[(.*?)\]\*\*:(.*?)(?=\n\n\*\*\[|$)'
        else:
            # Pattern cho timeline theo diễn biến: "**Tiêu đề diễn biến**"
            milestone_pattern = r'\*\*((?!Tóm tắt toàn cảnh).*?)\*\*(.*?)(?=\n\n\*\*(?!Tóm tắt toàn cảnh)|$)'
        
        # Tìm tất cả các mốc trong timeline
        matches = re.findall(milestone_pattern, raw_timeline, re.DOTALL)
        
        if not matches:
            print("Không tìm thấy mốc nào để cải thiện")
            return raw_timeline
        
        enhanced_timeline = raw_timeline
        
        # Xử lý từng mốc riêng biệt
        for match in matches:
            if timeline_type == "chronological":
                time_marker, content = match
                milestone_title = f"**[{time_marker}]**:{content}"
            else:
                title, content = match
                milestone_title = f"**{title}**{content}"
                
            # Kiểm tra nếu nội dung đã đủ chi tiết (>150 từ)
            content_words = len(content.split())
            if content_words >= 150:
                print(f"Mốc '{time_marker if timeline_type == 'chronological' else title}' đã đủ chi tiết ({content_words} từ)")
                continue
                
            # Tạo prompt cho việc đào sâu mốc sự kiện
            if timeline_type == "chronological":
                enhancement_prompt = f"""Bạn là chuyên gia biên tập timeline sự kiện. Hãy đào sâu và làm phong phú mốc sự kiện sau đây trong timeline về "{topic}".

THỜI GIAN: {time_marker}
NỘI DUNG HIỆN TẠI: {content.strip()}

YÊU CẦU:
1. Mở rộng nội dung thành ít nhất 150-200 từ với cấu trúc sau:
   - THÔNG TIN NỀN (30-40 từ): Bối cảnh trước khi sự kiện xảy ra
   - DIỄN BIẾN CHI TIẾT (60-80 từ): Mô tả đầy đủ sự kiện, ai làm gì, ở đâu, như thế nào
   - TÁC ĐỘNG & HẬU QUẢ (40-60 từ): Ảnh hưởng, phản ứng từ các bên liên quan
   - NGUỒN TIN (nếu có): Trích dẫn nguồn cụ thể

2. Bổ sung:
   - Các con số, dữ liệu cụ thể nếu có
   - Trích dẫn phát ngôn từ người liên quan
   - Ý kiến chuyên gia (nếu phù hợp)

QUAN TRỌNG:
- KHÔNG THAY ĐỔI Ý CHÍNH của mốc
- KHÔNG THÊM thông tin sai lệch
- GIỮ NGUYÊN thời gian

Chỉ trả về nội dung đã cải thiện, KHÔNG bao gồm thời gian."""
            else:
                enhancement_prompt = f"""Bạn là chuyên gia biên tập bài viết theo diễn biến. Hãy đào sâu và làm phong phú phần diễn biến sau đây về chủ đề "{topic}".

TIÊU ĐỀ DIỄN BIẾN: {title}
NỘI DUNG HIỆN TẠI: {content.strip()}

YÊU CẦU:
1. Mở rộng nội dung thành ít nhất 150-200 từ chia thành 3-4 đoạn văn:
   - Đoạn 1: Giới thiệu tổng quan về diễn biến này
   - Đoạn 2-3: Chi tiết và phân tích sâu
   - Đoạn cuối: Tác động và ý nghĩa của diễn biến

2. Bổ sung:
   - Các chi tiết cụ thể, số liệu
   - Trích dẫn phát ngôn từ người liên quan
   - Phân tích từ chuyên gia (nếu phù hợp)

QUAN TRỌNG:
- KHÔNG THAY ĐỔI Ý CHÍNH của diễn biến
- KHÔNG THÊM thông tin sai lệch
- GIỮ NGUYÊN quan điểm

Chỉ trả về nội dung đã cải thiện, KHÔNG bao gồm tiêu đề."""
            
            try:
                # Gọi LLM để đào sâu mốc sự kiện
                enhanced_content_response = await self.llm.ainvoke([
                    {"role": "system", "content": "Bạn là chuyên gia biên tập với khả năng mở rộng và làm phong phú nội dung mà không làm sai lệch ý chính."},
                    {"role": "user", "content": enhancement_prompt}
                ])
                
                enhanced_content = enhanced_content_response.content
                
                # Tạo mốc sự kiện mới
                if timeline_type == "chronological":
                    new_milestone = f"**[{time_marker}]**:{enhanced_content}"
                else:
                    new_milestone = f"**{title}**{enhanced_content}"
                
                # Thay thế mốc cũ bằng mốc mới trong timeline
                enhanced_timeline = enhanced_timeline.replace(milestone_title, new_milestone)
                
                print(f"Đã cải thiện mốc '{time_marker if timeline_type == 'chronological' else title}'")
                
            except Exception as e:
                print(f"Lỗi khi cải thiện mốc '{time_marker if timeline_type == 'chronological' else title}': {str(e)}")
                continue
        
        return enhanced_timeline
    
    def _format_timeline_result(self, topic: str, raw_result: str, urls: list = None, search_results: list = None) -> str:
        """
        Format kết quả timeline để đẹp hơn và loại bỏ nội dung bịa đặt
        
        Args:
            topic: Chủ đề timeline
            raw_result: Nội dung timeline gốc
            urls: Danh sách các URL từ phiên hiện tại
            search_results: Danh sách kết quả tìm kiếm có image_url
        """
        # In thông tin debug về search_results và hình ảnh
        print(f"\n===== FORMAT_TIMELINE_RESULT: KIỂM TRA DỮ LIỆU HÌNH ẢNH =====")
        
        # Tạo một danh sách để lưu URL hình ảnh (sẽ truyền cho post_process_timeline)
        image_urls_list = []
        
        if search_results is None:
            print("[DEBUG] search_results là None")
        else:
            print(f"[DEBUG] Số lượng search_results: {len(search_results)}")
            if search_results and len(search_results) > 0:
                image_count = 0
                for result in search_results:
                    if isinstance(result, dict):
                        # Tìm kiếm image_url từ nhiều trường có thể có
                        found_image = False
                        for field in ["image_url", "imageUrl", "imageURL", "thumb_url", "thumbnailUrl", "thumbnail", "image"]:
                            if field in result and result[field] and isinstance(result[field], str):
                                image_count += 1
                                image_urls_list.append(result[field])
                                print(f"[DEBUG] Tìm thấy hình ảnh trong result.{field}: {result[field]}")
                                found_image = True
                                break
                        
                        # Nếu không tìm thấy trong các trường thông thường, tìm trong text hoặc content
                        if not found_image:
                            for field in ["text", "content"]:
                                if field in result and isinstance(result[field], str):
                                    # Tìm URL hình ảnh có đuôi phổ biến
                                    image_pattern = r'(https?://\S+\.(?:jpg|jpeg|png|gif))'
                                    image_matches = re.findall(image_pattern, result[field])
                                    if image_matches:
                                        image_count += len(image_matches)
                                        image_urls_list.extend(image_matches)
                                        print(f"[DEBUG] Tìm thấy {len(image_matches)} URL hình ảnh trong {field}")
                                        for i, img in enumerate(image_matches[:3]):  # Chỉ hiển thị 3 URL đầu tiên để tránh log quá dài
                                            print(f"[DEBUG] - URL {i+1}: {img}")
                
                # Lọc các URL hình ảnh trùng lặp
                image_urls_list = list(set(image_urls_list))
                print(f"[DEBUG] Tổng cộng có {len(image_urls_list)} URL hình ảnh độc nhất")
                
                # Hiển thị mẫu URL hình ảnh để kiểm tra
                if image_count > 0:
                    for i, img in enumerate(image_urls_list[:5]):  # Chỉ hiển thị 5 URL đầu tiên
                        print(f"[DEBUG] Mẫu URL hình ảnh {i+1}: {img}")
        
        # Thêm header và footer
        formatted_result = f"# TIMELINE: {topic}\n\n"
        formatted_result += f"## Tổng quan\n"
        formatted_result += f"Timeline được tạo tự động bởi LangChain Agent sử dụng MCP.\n\n"
        
        # Thêm thông báo miễn trừ trách nhiệm về nguồn - CHỈ THÊM MỘT LẦN
        formatted_result += f"## Lưu ý về nguồn thông tin\n"
        if urls:
            formatted_result += f"**Thông tin trong timeline này được tổng hợp tự động. Độc giả nên xác minh thông tin từ các nguồn chính thức có URL đầy đủ. Tìm thấy {len(urls)} URL liên quan đến chủ đề.**\n\n"
        else:
            formatted_result += f"**Thông tin trong timeline này được tổng hợp tự động. Độc giả nên xác minh thông tin từ các nguồn chính thức có URL đầy đủ. Các trích dẫn nguồn không có URL cụ thể có thể không đáng tin cậy.**\n\n"
        
        formatted_result += f"## Các mốc thời gian quan trọng\n\n"
        formatted_result += raw_result
        
        # Thêm thông tin meta - không có năm
        current_time = datetime.now()
        timestamp = f"Ngày {current_time.day}-{current_time.month}, {current_time.hour}:{current_time.minute}"
        formatted_result += f"\n\n---\n*Timeline được tạo tự động vào {timestamp} bởi AI Agent*"
        
        # Nếu có URLs hình ảnh, thêm vào search_results để đảm bảo chúng được sử dụng
        if image_urls_list and not search_results:
            # Tạo search_results mới nếu chưa có
            search_results = []
        
        if image_urls_list and search_results:
            # Đảm bảo mỗi search_result đều có image_url
            for i, img_url in enumerate(image_urls_list):
                # Kiểm tra xem đã có search_result nào có image_url này chưa
                found = False
                for result in search_results:
                    if isinstance(result, dict) and "image_url" in result and result["image_url"] == img_url:
                        found = True
                        break
                
                # Nếu chưa có, thêm một search_result mới với image_url này
                if not found:
                    new_result = {
                        "image_url": img_url,
                        "url": f"https://image.source/{i+1}",  # URL giả để nhận dạng
                        "title": f"Hình ảnh {i+1} về {topic}"
                    }
                    search_results.append(new_result)
                    print(f"[DEBUG] Thêm search_result mới với image_url: {img_url}")
        
        print("===== KẾT THÚC FORMAT_TIMELINE_RESULT: KIỂM TRA DỮ LIỆU HÌNH ẢNH =====\n")
        
        # Áp dụng xử lý hậu kỳ để đảm bảo không có năm, không có nội dung bịa đặt và có nguồn tham khảo đầy đủ
        formatted_result = post_process_timeline(formatted_result, urls, search_results)
        
        return formatted_result
    
    def _save_timeline_to_file(self, topic: str, content: str):
        """
        Lưu timeline vào file markdown và vào thư mục phiên hiện tại
        """
        try:
            # Tạo tên file an toàn
            safe_topic = "".join(c for c in topic if c.isalnum() or c in (' ', '_', '-')).strip()
            safe_topic = safe_topic.replace(' ', '_')
            
            # Lưu vào thư mục gốc
            filename = f"agent_timeline_{safe_topic}.md"
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"Đã lưu timeline vào file: {filename}")
            
            # Lưu vào thư mục phiên hiện tại
            session_filename = f"timeline_{safe_topic}.md"
            session_filepath = os.path.join(self.session_log_dir, session_filename)
            with open(session_filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"Đã lưu timeline vào thư mục phiên: {session_filepath}")
            
            # Lưu metadata về timeline
            metadata = {
                "topic": topic,
                "timestamp": datetime.now().isoformat(),
                "session_id": self.session_id,
                "model": self.model_name,
                "file_path": session_filepath
            }
            
            metadata_filepath = os.path.join(self.session_log_dir, "timeline_metadata.json")
            with open(metadata_filepath, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            print(f"Lỗi khi lưu file: {str(e)}")
    
    async def close(self):
        """
        Đóng kết nối
        """
        if self.agent:
            await self.agent.close()

    async def generate_timeline_with_focus(self, topic: str, focus_people: List[str], milestone_count: int = 8, timeline_type: str = "chronological") -> str:
        """
        Tạo timeline với tập trung vào người cụ thể.
        Sử dụng tool choose_relevant_posts để tìm thông tin chi tiết về những người này
        
        Args:
            topic: Chủ đề cần tạo timeline
            focus_people: Danh sách người cần tập trung trong timeline
            milestone_count: Số mốc thời gian
            timeline_type: Loại timeline - "chronological" hoặc "storyline"
        """
        print(f"Dạng timeline: {timeline_type}, Số mốc: {milestone_count}")
                
        try:
            # Lấy thông tin tổng quan về chủ đề với tập trung vào người cụ thể
            search_query = f"{topic} liên quan đến {', '.join(focus_people)}"
            overview_info = await self._get_topic_overview(search_query)
            
            # Xác định các mốc thời gian chính với tập trung vào người cụ thể
            search_query_with_focus = f"{topic} với vai trò của {', '.join(focus_people)}"
            key_milestones = await self._identify_key_milestones(search_query_with_focus, overview_info, milestone_count, timeline_type)
            
            # Chuyển đổi key_milestones thành danh sách các mốc
            milestone_list = []
            for milestone in key_milestones:
                time_marker = milestone.get('time', 'Không xác định thời gian')
                title = milestone.get('title', 'Không có tiêu đề')
                milestone_text = f"{time_marker}: {title}"
                
                # Làm sạch time_marker để tránh năm bị thêm vào sai lệch
                clean_milestone_text = self._clean_time_marker(milestone_text)
                milestone_list.append(clean_milestone_text)
            
            # Xử lý từng mốc riêng biệt để chi tiết hóa
            result = await self._process_individual_milestones_with_focus(topic, milestone_list, focus_people, timeline_type)
            
            # Làm sạch nội dung cuối cùng
            final_result = self._final_content_cleanup(result)
            
            # Thu thập URL từ các tìm kiếm
            urls = await self._search_urls_directly(f"{topic} {', '.join(focus_people)}")
            
            # Format kết quả thành timeline hoàn chỉnh
            formatted_result = f"# Timeline: {topic} - Tập trung vào {', '.join(focus_people)}\n\n"
            formatted_result += f"## Tổng quan\n\n"
            formatted_result += f"Dưới đây là timeline về chủ đề **{topic}** với sự tập trung vào vai trò và hành động của **{', '.join(focus_people)}**.\n\n"
            
            # Thêm thông báo nguồn thông tin CHỈ MỘT LẦN
            formatted_result += f"## Lưu ý về nguồn thông tin\n"
            formatted_result += f"**Thông tin trong timeline này được tổng hợp tự động. Độc giả nên xác minh thông tin từ các nguồn chính thức có URL đầy đủ. Tìm thấy {len(urls)} URL liên quan đến chủ đề.**\n\n"
            
            formatted_result += f"## Các mốc thời gian quan trọng\n\n"
            formatted_result += final_result
                
            # Lưu kết quả vào file
            self._save_timeline_to_file(f"{topic}_focus_{focus_people[0]}", formatted_result)
                
            return formatted_result
                
        except Exception as e:
            error_msg = f"Lỗi khi tạo timeline cho '{topic}' với tập trung vào {focus_people}: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            return error_msg

    async def _process_individual_milestones_with_focus(self, topic: str, milestones: List[str], focus_people: List[str], timeline_type: str = "chronological") -> str:
        """
        Xử lý chi tiết từng mốc thời gian với tập trung vào người cụ thể
        
        Args:
            topic: Chủ đề timeline
            milestones: Danh sách các mốc thời gian
            focus_people: Danh sách người cần tập trung trong timeline
            timeline_type: Loại timeline
        """
        print(f"Đang xử lý chi tiết từng mốc cho '{topic}'...")
        
        # Tạo truy vấn để lấy thông tin về mỗi mốc thời gian
        search_query = f"{topic} liên quan đến {', '.join(focus_people)}"
        search_results = await self._search_information(search_query)
        
        # Xử lý từng mốc thời gian
        processed_milestones = []
        
        for i, milestone in enumerate(milestones, 1):
            print(f"Đang xử lý mốc {i}/{len(milestones)}: {milestone[:40]}...")
            
            # Trích xuất thông tin thời gian và tiêu đề từ milestone
            time_parts = milestone.split(':', 1)
            time_marker = time_parts[0].strip() if len(time_parts) > 0 else "Không xác định thời gian"
            title = time_parts[1].strip() if len(time_parts) > 1 else milestone
            
            # Tạo truy vấn cho mốc cụ thể
            milestone_query = f"{milestone} liên quan đến {', '.join(focus_people)} trong {topic}"
            
            # Tìm kiếm thông tin cụ thể cho milestone này
            milestone_search_results = await self._search_information(milestone_query)
            
            # Tổng hợp thông tin từ các nguồn để cung cấp cho LLM
            source_information = ""
            if milestone_search_results:
                source_information = "THÔNG TIN TỪ CÁC NGUỒN ĐÁNG TIN CẬY:\n\n"
                for idx, result in enumerate(milestone_search_results, 1):
                    title = result.get("title", "")
                    summary = result.get("summary", "")
                    url = result.get("url", "")
                    if title and summary:
                        source_information += f"Nguồn {idx}: {title}\n{summary}\n\n"
                    elif summary:
                        source_information += f"Nguồn {idx}: {summary}\n\n"
                    if url:
                        source_information += f"URL: {url}\n\n"
            
            # Nếu không tìm thấy thông tin cụ thể, sử dụng thông tin tổng quát
            if not milestone_search_results:
                source_information = "THÔNG TIN TỔNG QUÁT TỪ CÁC NGUỒN:\n\n"
                for idx, result in enumerate(search_results, 1):
                    title = result.get("title", "")
                    summary = result.get("summary", "")
                    url = result.get("url", "")
                    if title and summary:
                        source_information += f"Nguồn {idx}: {title}\n{summary}\n\n"
                    elif summary:
                        source_information += f"Nguồn {idx}: {summary}\n\n"
                    if url:
                        source_information += f"URL: {url}\n\n"
            
            # Chuẩn bị prompt để tạo nội dung chi tiết cho milestone
            prompt = f"""Viết chi tiết về mốc thời gian "{milestone}" trong timeline về "{topic}" với tập trung vào vai trò của {', '.join(focus_people)}.

{source_information}

YÊU CẦU QUAN TRỌNG:
1. Nội dung PHẢI dài 150-200 từ.
2. TUYỆT ĐỐI KHÔNG THÊM NĂM VÀO NGÀY THÁNG. KHÔNG BAO GIỜ THÊM NĂM VÀO MỐC THỜI GIAN, NGAY CẢ KHI BẠN BIẾT NĂM ĐÓ.
3. Chỉ sử dụng thông tin từ các nguồn đã cung cấp ở trên.
4. Tập trung vào vai trò, hành động, và phát ngôn của {', '.join(focus_people)} trong sự kiện này.
5. Tạo nội dung mốc thời gian với cấu trúc sau:
   - BỐI CẢNH: Mô tả ngắn gọn bối cảnh sự kiện và vai trò của {', '.join(focus_people)}.
   - DIỄN BIẾN CHI TIẾT: Mô tả chi tiết hành động, quyết định, và phát ngôn của {', '.join(focus_people)} trong sự kiện.
   - TÁC ĐỘNG & PHẢN ỨNG: Phân tích ảnh hưởng của hành động/lời nói của {', '.join(focus_people)} đến sự kiện và phản ứng từ các bên liên quan.
6. Đảm bảo nội dung có tính khách quan, chính xác, theo đúng sự thật đã nêu trong các nguồn.
7. Không được bịa đặt hoặc thêm thông tin không có trong nguồn.
8. Không được biến thông tin tiêu cực thành tích cực, hoặc ngược lại.
9. NẾU KHÔNG CÓ ĐỦ THÔNG TIN, hãy viết: "Theo các nguồn tin đã cung cấp, thông tin về vai trò của {', '.join(focus_people)} trong sự kiện này còn hạn chế. Tuy nhiên, có thể xác nhận rằng vào {time_marker}, có sự kiện liên quan đến {title} trong chủ đề {topic}."
"""
            
            # Gọi mô hình để tạo nội dung chi tiết
            try:
                detail_content = await self._generate_content(prompt)
                
                # Đảm bảo không có năm bị thêm vào sai lệch
                detail_content = self._remove_fabricated_years(detail_content)
                
                # Đảm bảo có trích dẫn nguồn
                detail_content = self._ensure_source_citation(detail_content, milestone_search_results if milestone_search_results else search_results)
                
                # Bọc nội dung trong định dạng markdown - KHÔNG thêm thông báo lặp lại
                formatted_content = f"**[{time_marker}]**: {title}\n\n{detail_content}"
                
                processed_milestones.append(formatted_content)
                
            except Exception as e:
                print(f"Lỗi khi tạo nội dung chi tiết cho mốc {time_marker}: {str(e)}")
                simple_content = f"**[{time_marker}]**: {title}\n\nKhông có thông tin chi tiết về vai trò của {', '.join(focus_people)} trong mốc này.\n\nNguồn tin: Không có nguồn cụ thể."
                processed_milestones.append(simple_content)
        
        # Kết hợp tất cả các mốc đã xử lý
        combined_result = "\n\n".join(processed_milestones)
        return combined_result
        
    def _ensure_source_citation(self, content: str, search_results: List[Dict]) -> str:
        """
        Đảm bảo nội dung có trích dẫn nguồn ở cuối và cung cấp thông tin từ nguồn nếu cần
        
        Args:
            content: Nội dung cần kiểm tra
            search_results: Danh sách kết quả tìm kiếm có URL, title và summary
            
        Returns:
            Nội dung đã được đảm bảo có trích dẫn nguồn và bổ sung thông tin nếu cần
        """
        if not search_results:
            return content
            
        # Kiểm tra xem nội dung đã có trích dẫn nguồn chưa
        has_citation = "Nguồn:" in content or "Nguồn :" in content or "Nguồn tham khảo:" in content
        content_lower = content.lower()
        has_apologetic_response = "tôi rất tiếc" in content_lower and "không thể tìm thấy" in content_lower
        content_too_short = len(content.split()) < 100
        
        # Nếu nội dung quá ngắn hoặc có lời xin lỗi, bổ sung thông tin từ summary
        if has_apologetic_response or content_too_short:
            # Thay thế hoàn toàn nội dung bằng thông tin từ nguồn
            enhanced_content = "Theo các nguồn tin đáng tin cậy:\n\n"
            
            # Thêm thông tin từ summary của các nguồn
            for i, result in enumerate(search_results, 1):
                title = result.get("title", "")
                summary = result.get("summary", "")
                if title and summary:
                    enhanced_content += f"{i}. {title}\n{summary}\n\n"
                elif summary:
                    enhanced_content += f"{i}. {summary}\n\n"
            
            # Thay thế content bằng enhanced_content
            content = enhanced_content
        elif "cần thêm thông tin" in content_lower or "chưa có thông tin" in content_lower:
            # Bổ sung thông tin từ nguồn nhưng không thay thế hoàn toàn
            additional_info = "\n\nThông tin bổ sung từ các nguồn đáng tin cậy:\n\n"
            
            # Thêm thông tin từ summary của các nguồn
            for i, result in enumerate(search_results, 1):
                title = result.get("title", "")
                summary = result.get("summary", "")
                if title and summary:
                    additional_info += f"{i}. {title}\n{summary}\n\n"
                elif summary:
                    additional_info += f"{i}. {summary}\n\n"
            
            # Thêm thông tin bổ sung vào nội dung
            content += additional_info
            
        # Thêm trích dẫn nguồn nếu chưa có
        if not has_citation:
            # Lấy URL từ kết quả tìm kiếm
            urls = [result.get("url", "") for result in search_results if "url" in result]
            if not urls:
                return content
                
            # Sử dụng tất cả URL để trích dẫn
            selected_urls = urls
            
            # Thêm trích dẫn nguồn vào cuối nội dung
            source_citation = "\n\nNguồn tham khảo: " + ", ".join(selected_urls)
            
            return content + source_citation
        
        return content
    
    def _final_content_cleanup(self, content: str) -> str:
        """
        Hậu xử lý toàn bộ nội dung để đảm bảo chất lượng
        """
        # Xóa các dấu hiệu bịa đặt năm
        content = self._remove_fabricated_years(content)
        
        # Xóa bỏ các mẫu ngày tháng năm cụ thể trong tiêu đề mốc thời gian
        import re
        content = re.sub(r'\*\*\[(\d{1,2})/(\d{1,2})/(\d{4})\]\*\*', r'**[Ngày \1-\2]**', content)
        
        # Thay đổi các mốc có định dạng "**[XX/XX/XXXX]**" thành "**[Ngày XX-XX]**"
        content = re.sub(r'\*\*\[(\d{2})/(\d{2})/\d{4}\]\*\*', r'**[Ngày \1-\2]**', content)
        
        return content

    def _clean_time_marker(self, time_marker: str) -> str:
        """
        Loại bỏ năm khỏi time_marker nếu có dấu hiệu là năm được thêm vào mà không có trong nguồn gốc
        
        Args:
            time_marker: Chuỗi thời gian cần làm sạch
            
        Returns:
            Chuỗi thời gian đã được làm sạch, loại bỏ năm nếu có
        """
        # Mẫu tìm năm tự thêm vào: /\d{4}/ hoặc -\d{4}
        import re
        
        # Kiểm tra xem time_marker có định dạng dd/mm/yyyy hoặc dd-mm-yyyy không
        date_with_year_pattern = r'(\d{1,2})[/-](\d{1,2})[/-](\d{4})'
        match = re.search(date_with_year_pattern, time_marker)
        if match:
            # Nếu có năm, thay thế bằng định dạng không có năm
            day, month = match.group(1), match.group(2)
            return f"Ngày {day}-{month}"
        
        # Kiểm tra mẫu "Tháng X năm YYYY" hoặc "Tháng X/YYYY"
        month_year_pattern = r'(Tháng\s+\d{1,2})(?:\s+năm|\s*/)\s*(\d{4})'
        match = re.search(month_year_pattern, time_marker, re.IGNORECASE)
        if match:
            # Trả về chỉ phần tháng
            return match.group(1)
        
        # Kiểm tra các mẫu thời gian khác
        # Ví dụ: "Chiều 18-5-2023" -> "Chiều 18-5"
        time_of_day_pattern = r'(Sáng|Chiều|Tối|Trưa)(?:\s+ngày)?\s+(\d{1,2})[/-](\d{1,2})[/-](\d{4})'
        match = re.search(time_of_day_pattern, time_marker, re.IGNORECASE)
        if match:
            time_of_day, day, month = match.group(1), match.group(2), match.group(3)
            return f"{time_of_day} {day}-{month}"
        
        return time_marker
        
    def _remove_fabricated_years(self, content: str) -> str:
        """
        Loại bỏ các năm có dấu hiệu bị thêm vào mà không có trong nguồn gốc
        
        Args:
            content: Nội dung timeline cần xử lý
            
        Returns:
            Nội dung timeline đã được xử lý để loại bỏ các năm giả mạo
        """
        import re
        
        # Mẫu tìm các định dạng ngày tháng có năm phổ biến
        patterns = [
            # Ngày dd/mm/yyyy hoặc dd-mm-yyyy
            (r'(\d{1,2})[/-](\d{1,2})[/-](\d{4})', r'\1-\2'),
            
            # Tháng mm/yyyy hoặc Tháng mm năm yyyy
            (r'(Tháng\s+\d{1,2})(?:\s+năm|\s*/)\s*(\d{4})', r'\1'),
            
            # Thời điểm trong ngày + ngày có năm: Sáng/Chiều/Tối ngày dd/mm/yyyy
            (r'(Sáng|Chiều|Tối|Trưa)(?:\s+ngày)?\s+(\d{1,2})[/-](\d{1,2})[/-](\d{4})', r'\1 \2-\3'),
            
            # Năm yyyy
            (r'(Năm\s+)(\d{4})', r'Một năm'),
            
            # Đầu/Giữa/Cuối năm yyyy
            (r'(Đầu|Giữa|Cuối)(\s+năm\s+)(\d{4})', r'\1\2'),
            
            # Quý x/yyyy hoặc Quý x năm yyyy
            (r'(Quý\s+[1-4])(?:/|\s+năm\s+)(\d{4})', r'\1'),
        ]
        
        # Áp dụng các mẫu thay thế
        for pattern, replacement in patterns:
            content = re.sub(pattern, replacement, content)
            
        return content

    async def _search_urls_directly(self, topic: str) -> list:
        """
        Tìm kiếm URL trực tiếp từ MCP Agent và lưu kết quả vào thư mục phiên
        
        Args:
            topic: Chủ đề cần tìm kiếm
            
        Returns:
            Danh sách các URL tìm thấy
        """
        try:
            print(f"Đang tìm kiếm URL trực tiếp cho chủ đề: '{topic}'")
            
            # Tạo tên file log dựa trên chủ đề
            safe_topic = "".join(c for c in topic if c.isalnum() or c in (' ', '_', '-')).strip().replace(' ', '_')
            search_log_file = f"search_{safe_topic}_{datetime.now().strftime('%H%M%S')}.json"
            search_log_path = os.path.join(self.session_log_dir, search_log_file)
            
            # Gọi get_big_story để tìm kiếm thông tin
            search_query = f"Tìm kiếm thông tin chi tiết về {topic} và trả về các URL nguồn"
            result = await self.agent.agent.ainvoke({"input": search_query})
            
            # Lưu kết quả tìm kiếm vào thư mục phiên
            with open(search_log_path, 'w', encoding='utf-8') as f:
                json.dump({"topic": topic, "search_query": search_query, "result": result}, f, ensure_ascii=False, indent=2)
            
            # Trích xuất URL từ kết quả
            urls = []
            if "output" in result:
                output = result["output"]
                url_pattern = r'https?://\S+'
                found_urls = re.findall(url_pattern, output)
                
                # Làm sạch URL
                for url in found_urls:
                    clean_url = url.rstrip('\\').rstrip('"').rstrip("'").rstrip('.')
                    if clean_url.startswith("http") and len(clean_url) > 10:
                        urls.append(clean_url)
            
            print(f"Đã tìm thấy {len(urls)} URL từ tìm kiếm trực tiếp cho chủ đề '{topic}'")
            
            # Lưu danh sách URL tìm thấy
            urls_log_path = os.path.join(self.session_log_dir, f"urls_{safe_topic}.json")
            with open(urls_log_path, 'w', encoding='utf-8') as f:
                json.dump({"topic": topic, "urls": urls}, f, ensure_ascii=False, indent=2)
            
            return urls
            
        except Exception as e:
            print(f"Lỗi khi tìm kiếm URL trực tiếp: {str(e)}")
            return []

    async def _search_information(self, query: str) -> List[Dict]:
        """
        Tìm kiếm thông tin liên quan đến query từ MCP Agent
        
        Args:
            query: Câu truy vấn tìm kiếm
            
        Returns:
            Danh sách các kết quả tìm kiếm với URL và summary
        """
        print(f"Tìm kiếm thông tin tổng hợp với query: {query}")
        
        try:
            # Import các thư viện cần thiết
            import json
            import re
            import traceback
            
            # Gọi agent để tìm kiếm thông tin
            search_results = []
            
            # Đảm bảo agent đã được khởi tạo
            if not self.agent.agent:
                await self.agent.setup_agent()
            
            # Tạo câu truy vấn tìm kiếm cho MCP
            search_mcp_query = f"""
            Tìm kiếm thông tin chi tiết về: "{query}"
            
            Yêu cầu:
            1. Sử dụng tool get_big_story để tìm kiếm thông tin
            2. Lấy thông tin từ ít nhất 3-5 nguồn đáng tin cậy
            3. Thu thập đủ chi tiết về các sự kiện quan trọng
            4. Trả về thông tin dưới dạng danh sách với URL và tóm tắt
            
            Hãy bắt đầu bằng cách gọi tool get_big_story.
            """
            
            try:
                # Sử dụng agent.agent.ainvoke để lấy thông tin tìm kiếm
                result = await self.agent.agent.ainvoke({"input": search_mcp_query})
                
                # Kiểm tra các trường logs để tìm trực tiếp kết quả từ get_big_story
                if "intermediate_steps" in result:
                    for step in result["intermediate_steps"]:
                        if len(step) >= 2 and isinstance(step[1], dict) and "log" in step[1]:
                            log_data = step[1]["log"]
                            if isinstance(log_data, dict) and log_data.get("tool_name") == "get_big_story" and log_data.get("success"):
                                # Đây là kết quả từ get_big_story
                                print("Đã tìm thấy kết quả trực tiếp từ get_big_story trong logs")
                                
                                if "content" in log_data and log_data["content"]:
                                    try:
                                        # Thử parse content thành JSON
                                        content_data = json.loads(log_data["content"])
                                        if isinstance(content_data, dict) and "posts" in content_data:
                                            posts = content_data["posts"]
                                            for post in posts:
                                                # Tìm kiếm các trường hình ảnh khác nhau trong post
                                                image_url = ""
                                                if "image_url" in post and post["image_url"]:
                                                    image_url = post["image_url"]
                                                    print(f"[MCP_RESPONSE] Tìm thấy image_url trong post: {image_url}")
                                                elif "imageUrl" in post and post["imageUrl"]:
                                                    image_url = post["imageUrl"]
                                                    print(f"[MCP_RESPONSE] Tìm thấy imageUrl trong post: {image_url}")
                                                elif "thumb_url" in post and post["thumb_url"]:
                                                    image_url = post["thumb_url"]
                                                    print(f"[MCP_RESPONSE] Tìm thấy thumb_url trong post: {image_url}")
                                                elif "thumbnailUrl" in post and post["thumbnailUrl"]:
                                                    image_url = post["thumbnailUrl"]
                                                    print(f"[MCP_RESPONSE] Tìm thấy thumbnailUrl trong post: {image_url}")
                                                elif "thumbnail" in post and post["thumbnail"]:
                                                    image_url = post["thumbnail"]
                                                    print(f"[MCP_RESPONSE] Tìm thấy thumbnail trong post: {image_url}")
                                                
                                                # Tìm kiếm hình ảnh trong cấu trúc lồng nhau
                                                if not image_url and "media" in post:
                                                    media = post["media"]
                                                    if isinstance(media, dict):
                                                        for key in ["image", "image_url", "imageUrl", "thumb", "thumbnail", "url"]:
                                                            if key in media and media[key]:
                                                                image_url = media[key]
                                                                print(f"[MCP_RESPONSE] Tìm thấy hình ảnh trong media.{key}: {image_url}")
                                                                break
                                                    elif isinstance(media, list) and len(media) > 0:
                                                        first_media = media[0]
                                                        if isinstance(first_media, dict):
                                                            for key in ["image", "image_url", "imageUrl", "thumb", "thumbnail", "url"]:
                                                                if key in first_media and first_media[key]:
                                                                    image_url = first_media[key]
                                                                    print(f"[MCP_RESPONSE] Tìm thấy hình ảnh trong media[0].{key}: {image_url}")
                                                                    break
                                                
                                                # In ra tất cả các khóa trong post để debug
                                                print(f"[MCP_RESPONSE] Tất cả các khóa trong post: {list(post.keys())}")
                                                
                                                search_results.append({
                                                    "url": post.get("url", ""),
                                                    "title": post.get("title", ""),
                                                    "text": post.get("text", post.get("summary", "")),
                                                    "source": post.get("source", ""),
                                                    "image_url": image_url
                                                })
                                            print(f"Đã parse được {len(search_results)} kết quả từ content JSON")
                                    except:
                                        # Nếu không parse được JSON, lưu toàn bộ content vào 1 kết quả
                                        search_results.append({
                                            "text": log_data["content"],
                                            "title": query,
                                            "source": "MCP get_big_story"
                                        })
                                        print("Đã lưu toàn bộ content từ get_big_story")
                
                if not search_results and "output" in result:
                    # Xử lý kết quả để lấy URL và summary
                    lines = str(result["output"]).split('\n')
                    current_url = None
                    current_title = None
                    current_summary = []
                    
                    # Thử parse toàn bộ output thành JSON
                    try:
                        output_json = json.loads(result["output"])
                        if isinstance(output_json, list):
                            for item in output_json:
                                if isinstance(item, dict):
                                    search_results.append({
                                        "url": item.get("url", ""),
                                        "title": item.get("title", ""),
                                        "text": item.get("text", item.get("summary", "")),
                                        "source": item.get("source", ""),
                                        "image_url": item.get("image_url", "")
                                    })
                            print(f"Đã parse được {len(search_results)} kết quả từ output JSON")
                    except:
                        pass
                    
                    # Nếu vẫn không có kết quả, thử parse từng dòng
                    if not search_results:
                        for line in lines:
                            # Kiểm tra nếu dòng chứa URL
                            if line.startswith('{') and ('"url":' in line or '"title":' in line or '"summary":' in line or '"text":' in line):
                                # JSON format
                                try:
                                    article_data = json.loads(line)
                                    search_results.append({
                                        "url": article_data.get("url", ""),
                                        "title": article_data.get("title", ""),
                                        "text": article_data.get("text", article_data.get("summary", "")),
                                        "source": article_data.get("source", ""),
                                        "image_url": article_data.get("image_url", "")
                                    })
                                    continue
                                except:
                                    pass
                            
                            if '"title":' in line:
                                title_match = re.search(r'"title":\s*"([^"]+)"', line)
                                if title_match:
                                    current_title = title_match.group(1)
                            
                            if '"url":' in line:
                                url_match = re.search(r'"url":\s*"([^"]+)"', line)
                                if url_match and url_match.group(1).startswith("http"):
                                    # Nếu đã có URL trước đó, lưu vào kết quả
                                    if current_url and current_summary:
                                        search_results.append({
                                            "url": current_url,
                                            "title": current_title or "",
                                            "text": '\n'.join(current_summary),
                                            "source": "",
                                            "image_url": ""
                                        })
                                        current_summary = []
                                        current_title = None
                                    
                                    # Lấy URL mới
                                    current_url = url_match.group(1)
                            
                            if '"summary":' in line or '"text":' in line:
                                summary_match = re.search(r'"(summary|text)":\s*"([^"]+)"', line)
                                if summary_match:
                                    current_summary.append(summary_match.group(2))
                            elif current_url and line.strip() and not ('"' in line and ':' in line):
                                # Thêm dòng vào summary của URL hiện tại nếu không phải là một field JSON khác
                                current_summary.append(line)
                        
                        # Thêm URL cuối cùng nếu có
                        if current_url and current_summary:
                            search_results.append({
                                "url": current_url,
                                "title": current_title or "",
                                "text": '\n'.join(current_summary),
                                "source": "",
                                "image_url": ""
                            })
            except Exception as e:
                print(f"Lỗi khi tìm kiếm thông tin từ agent: {str(e)}")
                traceback.print_exc()
            
            # Nếu không tìm thấy kết quả từ agent, sử dụng phương pháp trực tiếp
            if not search_results:
                try:
                    # Thử dùng tool get_big_story trực tiếp
                    direct_query = {"query": query}
                    print(f"Thử gọi get_big_story trực tiếp với query: {query}")
                    big_story_result = await self.agent.agent.ainvoke({
                        "input": f"get_big_story\n\n{json.dumps(direct_query)}"
                    })
                    
                    # Xử lý raw output
                    if "output" in big_story_result:
                        raw_output = big_story_result["output"]
                        print(f"Nhận được raw output từ get_big_story có độ dài {len(str(raw_output))} ký tự")
                        
                        # Lưu raw output để phân tích
                        search_results.append({
                            "title": f"Kết quả tìm kiếm cho: {query}",
                            "text": str(raw_output),
                            "source": "MCP get_big_story raw output",
                            "image_url": ""
                        })
                    
                    # Nếu có intermediate_steps, kiểm tra kết quả từ get_big_story
                    if "intermediate_steps" in big_story_result:
                        for step in big_story_result["intermediate_steps"]:
                            if len(step) >= 2 and isinstance(step[1], dict) and "log" in step[1]:
                                log_data = step[1]["log"]
                                if isinstance(log_data, dict) and log_data.get("tool_name") == "get_big_story" and log_data.get("success"):
                                    if "content" in log_data and log_data["content"]:
                                        search_results.append({
                                            "title": f"MCP Content: {query}",
                                            "text": log_data["content"],
                                            "source": "MCP get_big_story content",
                                            "image_url": ""
                                        })
                except Exception as e:
                    print(f"Lỗi khi tìm kiếm thông tin trực tiếp: {str(e)}")
                    traceback.print_exc()
            
            # Nếu vẫn không tìm thấy kết quả, sử dụng các URL mặc định với summary
           
            
            # Thống nhất các trường dữ liệu
            for result in search_results:
                # Đảm bảo tất cả kết quả đều có các trường cần thiết
                if "url" not in result:
                    result["url"] = ""
                if "title" not in result:
                    result["title"] = ""
                if "text" not in result and "summary" in result:
                    result["text"] = result["summary"]
                elif "text" not in result:
                    result["text"] = ""
                if "source" not in result:
                    result["source"] = ""
                
                # Tìm kiếm hình ảnh từ nhiều nguồn khác nhau
                image_url = None
                
                # 1. Kiểm tra các tên trường có thể có
                if "image_url" in result and result["image_url"]:
                    image_url = result["image_url"]
                    print(f"[MCP] Tìm thấy image_url: {image_url}")
                elif "imageUrl" in result and result["imageUrl"]:
                    image_url = result["imageUrl"]
                    print(f"[MCP] Tìm thấy imageUrl: {image_url}")
                    result["image_url"] = image_url  # Chuẩn hóa
                elif "imageURL" in result and result["imageURL"]:
                    image_url = result["imageURL"]
                    print(f"[MCP] Tìm thấy imageURL: {image_url}")
                    result["image_url"] = image_url  # Chuẩn hóa
                elif "image" in result and result["image"]:
                    image_url = result["image"]
                    print(f"[MCP] Tìm thấy image: {image_url}")
                    result["image_url"] = image_url  # Chuẩn hóa
                
                # 2. Tìm kiếm trong trường text nếu là string
                if not image_url and "text" in result and isinstance(result["text"], str):
                    text = result["text"]
                    # Tìm URL hình ảnh có đuôi phổ biến
                    import re
                    image_matches = re.findall(r'(https?://\S+\.(?:jpg|jpeg|png|gif))', text)
                    if image_matches:
                        image_url = image_matches[0]
                        print(f"[MCP] Tìm thấy URL hình ảnh trong text: {image_url}")
                        result["image_url"] = image_url  # Lưu lại
                    
                    # Tìm theo pattern JSON
                    image_pattern = r'"image(?:_url|Url|URL)?"\s*:\s*"(https?://\S+)"'
                    image_matches = re.findall(image_pattern, text)
                    if image_matches:
                        image_url = image_matches[0]
                        print(f"[MCP] Tìm thấy URL hình ảnh theo pattern JSON: {image_url}")
                        result["image_url"] = image_url  # Lưu lại
                
                # 3. Nếu không tìm thấy, thử phân tích cấu trúc JSON trong nội dung
                if not image_url and "text" in result and isinstance(result["text"], str):
                    try:
                        import json
                        # Tìm kiếm cấu trúc JSON có thể chứa trong text
                        text = result["text"]
                        json_pattern = r'\{.*\}'
                        json_matches = re.findall(json_pattern, text, re.DOTALL)
                        
                        for json_str in json_matches:
                            try:
                                json_data = json.loads(json_str)
                                if isinstance(json_data, dict):
                                    # Tìm kiếm các trường hình ảnh trong JSON
                                    if "image_url" in json_data and json_data["image_url"]:
                                        image_url = json_data["image_url"]
                                        print(f"[MCP] Tìm thấy image_url trong JSON: {image_url}")
                                        result["image_url"] = image_url
                                        break
                                    elif "imageUrl" in json_data and json_data["imageUrl"]:
                                        image_url = json_data["imageUrl"]
                                        print(f"[MCP] Tìm thấy imageUrl trong JSON: {image_url}")
                                        result["image_url"] = image_url
                                        break
                                    elif "image" in json_data and json_data["image"]:
                                        image_url = json_data["image"]
                                        print(f"[MCP] Tìm thấy image trong JSON: {image_url}")
                                        result["image_url"] = image_url
                                        break
                            except:
                                # Ignore JSON parsing errors
                                pass
                    except:
                        # Ignore any JSON processing errors
                        pass
                
                # Nếu vẫn không tìm thấy hình ảnh, gán trường image_url để tránh kiểm tra lại
                if "image_url" not in result:
                    result["image_url"] = ""
                
                # In ra thông tin về image_url nếu có
                if "image_url" in result and result["image_url"]:
                    print(f"Tìm thấy image_url: {result['image_url']} cho URL: {result['url']}")
                elif "image_url" not in result:
                    result["image_url"] = ""
            
            print(f"Đã tìm thấy {len(search_results)} kết quả cho query: {query}")
            return search_results
            
        except Exception as e:
            print(f"Lỗi khi tìm kiếm thông tin: {str(e)}")
            traceback.print_exc()
            return []

    async def edit_timeline_content(self, topic: str, section_to_edit: str, new_content: str, edit_type: str = "replace") -> str:
        """
        Chỉnh sửa một phần cụ thể của timeline đã tạo
        
        Args:
            topic: Chủ đề của timeline cần chỉnh sửa
            section_to_edit: Phần cần chỉnh sửa (tiêu đề mốc thời gian hoặc đoạn văn bản)
            new_content: Nội dung mới để thay thế hoặc bổ sung
            edit_type: Loại chỉnh sửa - "replace" (thay thế) hoặc "append" (bổ sung)
            
        Returns:
            Timeline đã được chỉnh sửa
        """
        try:
            # Tạo tên file an toàn
            safe_topic = "".join(c for c in topic if c.isalnum() or c in (' ', '_', '-')).strip()
            safe_topic = safe_topic.replace(' ', '_')
            
            # Đường dẫn đến file timeline
            filename = f"agent_timeline_{safe_topic}.md"
            
            # Kiểm tra xem file có tồn tại không
            if not os.path.exists(filename):
                return f"Không tìm thấy timeline cho chủ đề '{topic}'. Vui lòng tạo timeline trước khi chỉnh sửa."
            
            # Đọc nội dung file
            with open(filename, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Tìm và chỉnh sửa phần cần thay đổi
            if section_to_edit in content:
                if edit_type == "replace":
                    # Xác định phạm vi cần thay thế
                    section_start = content.find(section_to_edit)
                    
                    # Tìm điểm kết thúc của section (mốc tiếp theo hoặc cuối file)
                    next_section_marker = "**[" 
                    next_section_start = content.find(next_section_marker, section_start + len(section_to_edit))
                    
                    if next_section_start == -1:
                        # Nếu là mốc cuối cùng, tìm đến footer
                        next_section_start = content.find("---\n*Timeline", section_start)
                    
                    if next_section_start == -1:
                        # Nếu không tìm thấy footer, lấy đến hết file
                        section_end = len(content)
                    else:
                        section_end = next_section_start
                    
                    # Thay thế nội dung
                    new_section = f"{section_to_edit}\n\n{new_content}"
                    new_content = content[:section_start] + new_section + content[section_end:]
                    
                elif edit_type == "append":
                    # Thêm nội dung mới vào sau section
                    section_pos = content.find(section_to_edit) + len(section_to_edit)
                    new_content = content[:section_pos] + "\n\n" + new_content + content[section_pos:]
            else:
                # Nếu không tìm thấy section, thêm mốc mới vào cuối timeline
                # Tìm vị trí cuối cùng trước footer
                footer_pos = content.find("---\n*Timeline")
                if footer_pos == -1:
                    # Nếu không có footer, thêm vào cuối
                    new_content = content + "\n\n" + new_content
                else:
                    # Thêm mốc mới trước footer
                    new_content = content[:footer_pos] + "\n\n" + new_content + "\n\n" + content[footer_pos:]
            
            # Làm sạch nội dung để đảm bảo không có năm bị thêm vào sai lệch
            new_content = self._remove_fabricated_years(new_content)
            new_content = self._final_content_cleanup(new_content)
            
            # Lưu nội dung đã chỉnh sửa
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            # Lưu vào thư mục phiên hiện tại
            session_filename = f"timeline_{safe_topic}.md"
            session_filepath = os.path.join(self.session_log_dir, session_filename)
            with open(session_filepath, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            return new_content
            
        except Exception as e:
            error_msg = f"Lỗi khi chỉnh sửa timeline: {str(e)}"
            print(error_msg)
            return error_msg
            
    async def add_new_milestone(self, topic: str, time_marker: str, title: str, content: str) -> str:
        """
        Thêm một mốc thời gian mới vào timeline đã tạo
        
        Args:
            topic: Chủ đề của timeline cần chỉnh sửa
            time_marker: Thời gian của mốc mới (ví dụ: "Ngày 15-6")
            title: Tiêu đề của mốc mới
            content: Nội dung chi tiết của mốc mới
            
        Returns:
            Timeline đã được cập nhật
        """
        # Làm sạch time_marker
        time_marker = self._clean_time_marker(time_marker)
        
        # Tạo nội dung mốc mới
        new_milestone = f"**[{time_marker}]**: {title}\n\n{content}"
        
        # Thêm mốc mới vào timeline
        return await self.edit_timeline_content(topic, "## Các mốc thời gian quan trọng", new_milestone, "append")
        
    async def edit_milestone(self, topic: str, milestone_marker: str, new_content: str) -> str:
        """
        Chỉnh sửa một mốc thời gian cụ thể trong timeline
        
        Args:
            topic: Chủ đề của timeline cần chỉnh sửa
            milestone_marker: Đánh dấu mốc cần chỉnh sửa (ví dụ: "**[Ngày 18-5]**: Phát hiện kẹo Kera")
            new_content: Nội dung mới cho mốc thời gian
            
        Returns:
            Timeline đã được cập nhật
        """
        return await self.edit_timeline_content(topic, milestone_marker, new_content, "replace")
        
    async def refresh_milestone_with_search(self, topic: str, time_marker: str, title: str, current_content: str = "") -> str:
        """
        Làm mới nội dung mốc thời gian bằng cách sử dụng get_big_story để tìm kiếm thông tin
        và cập nhật nội dung dựa trên tiêu đề và chủ đề
        
        Args:
            topic: Chủ đề của timeline
            time_marker: Thời gian của mốc (ví dụ: "Ngày 15-6")
            title: Tiêu đề của mốc
            current_content: Nội dung hiện tại của mốc (tùy chọn)
            
        Returns:
            Nội dung mới đã làm mới cho mốc thời gian
        """
        try:
            print(f"Đang làm mới mốc '{time_marker}: {title}' cho chủ đề '{topic}'...")
            
            # Xác định query tìm kiếm từ tiêu đề và chủ đề
            search_query = f"{topic} {title}"
            print(f"Query tìm kiếm: '{search_query}'")
            
            # Gọi get_big_story để tìm kiếm thông tin
            search_results = await self._search_information(search_query)
            
            if not search_results:
                print(f"Không tìm thấy kết quả tìm kiếm cho '{search_query}'")
                # Tạo query đơn giản hơn
                simplified_query = topic
                print(f"Thử lại với query đơn giản hơn: '{simplified_query}'")
                search_results = await self._search_information(simplified_query)
                
                if not search_results:
                    print(f"Vẫn không tìm thấy kết quả tìm kiếm cho '{simplified_query}'")
                    return current_content
            
            print(f"Đã tìm thấy {len(search_results)} kết quả cho query: {search_query}")
            
            # Thu thập nội dung từ kết quả tìm kiếm
            search_content = ""
            for i, result in enumerate(search_results):
                print(f"Kết quả #{i+1} - Cấu trúc: {list(result.keys())}")
                
                if 'text' in result and result['text']:
                    search_content += result['text'] + "\n\n"
                elif 'content' in result and result['content']:
                    search_content += result['content'] + "\n\n"
                elif 'snippet' in result and result['snippet']:
                    search_content += result['snippet'] + "\n\n"
                elif 'summary' in result and result['summary']:
                    search_content += result['summary'] + "\n\n"
                elif 'description' in result and result['description']:
                    search_content += result['description'] + "\n\n"
                
                # Thêm thông tin nguồn nếu có
                if 'url' in result and result['url']:
                    search_content += f"Nguồn: {result['url']}\n"
                elif 'source' in result and result['source']:
                    search_content += f"Nguồn: {result['source']}\n"
                
                search_content += "\n---\n\n"
            
            # Nếu không tìm thấy nội dung hữu ích, thử trích xuất thông tin từ cấu trúc kết quả
            if not search_content.strip():
                print(f"Không trích xuất được nội dung từ kết quả tìm kiếm theo cách thông thường")
                # Thử trích xuất nội dung từ bất kỳ trường nào có thể
                for i, result in enumerate(search_results):
                    print(f"Thử trích xuất tất cả thông tin từ kết quả #{i+1}")
                    
                    # Nếu có title, thêm vào search_content
                    if 'title' in result and result['title']:
                        search_content += f"Tiêu đề #{i+1}: {result['title']}\n\n"
                    
                    # Chuyển đổi kết quả thành chuỗi JSON để dễ đọc
                    try:
                        import json
                        # Lọc ra các trường có giá trị để dễ đọc
                        filtered_result = {}
                        for key, value in result.items():
                            if value and isinstance(value, (str, int, float, bool, list, dict)):
                                if key not in ['content', 'text', 'summary', 'description']:  # Các trường đã xử lý
                                    filtered_result[key] = value
                        
                        if filtered_result:
                            result_str = json.dumps(filtered_result, ensure_ascii=False, indent=2)
                            search_content += f"Thông tin bổ sung #{i+1}:\n{result_str}\n\n"
                    except Exception as e:
                        print(f"Lỗi khi chuyển đổi kết quả thành JSON: {str(e)}")
                    
                    search_content += "---\n\n"
            
            # Nếu vẫn không có nội dung, giữ nguyên nội dung hiện tại
            if not search_content.strip():
                print(f"Không trích xuất được bất kỳ nội dung nào từ kết quả tìm kiếm cho '{search_query}'")
                return current_content
                
            print(f"Đã trích xuất được {len(search_content)} ký tự từ kết quả tìm kiếm")
                
            # Prompt để tạo nội dung mới dựa trên kết quả tìm kiếm
            prompt = f"""
            Hãy làm mới và cải thiện nội dung mốc thời gian sau đây dựa trên thông tin tìm kiếm:
            
            Chủ đề: {topic}
            Thời gian: {time_marker}
            Tiêu đề: {title}
            
            Nội dung hiện tại:
            {current_content}
            
            Thông tin tìm kiếm mới:
            {search_content}
            
            Yêu cầu:
            1. Sử dụng thông tin tìm kiếm mới để cập nhật và làm giàu nội dung hiện tại
            2. Tập trung vào các sự kiện thực tế và chi tiết cụ thể
            3. Bổ sung thông tin về thời gian, địa điểm, người liên quan và ảnh hưởng
            4. Đảm bảo tính chính xác và khách quan của thông tin
            5. Viết với giọng điệu mạch lạc, khách quan, phù hợp với timeline
            6. TUYỆT ĐỐI KHÔNG bịa đặt thông tin không có trong dữ liệu tìm kiếm
            7. Nếu thông tin tìm kiếm mới không liên quan, hãy giữ nguyên và cải thiện nội dung hiện tại
            8. Nếu thông tin tìm kiếm chỉ có cấu trúc JSON, hãy trích xuất những thông tin hữu ích từ đó
            
            Trả về nội dung đã cải thiện, KHÔNG bao gồm tiêu đề.
            """
            
            # Gọi LLM để tạo nội dung mới
            result = await self.llm.ainvoke([
                {"role": "system", "content": "Bạn là chuyên gia viết nội dung lịch sử và timeline. Nhiệm vụ của bạn là làm mới và cải thiện nội dung mốc thời gian dựa trên thông tin tìm kiếm mới. Hãy đảm bảo nội dung đầy đủ, chính xác và có tính thuyết phục cao. TUYỆT ĐỐI KHÔNG bịa đặt thông tin."},
                {"role": "user", "content": prompt}
            ])
            
            # Xử lý nội dung đã tạo
            new_content = result.content
            
            # Làm sạch nội dung để đảm bảo không có năm bị thêm vào sai lệch
            new_content = self._remove_fabricated_years(new_content)
            new_content = self._final_content_cleanup(new_content)
            
            print(f"Đã làm mới mốc '{time_marker}: {title}' thành công")
            return new_content
            
        except Exception as e:
            error_msg = f"Lỗi khi làm mới mốc thời gian: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            return current_content

# Demo sử dụng
async def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Timeline Generator và Editor')
    subparsers = parser.add_subparsers(dest='command', help='Các lệnh có sẵn')
    
    # Lệnh tạo timeline mới
    create_parser = subparsers.add_parser('create', help='Tạo timeline mới')
    create_parser.add_argument('--topic', required=True, help='Chủ đề của timeline')
    create_parser.add_argument('--milestones', type=int, default=8, help='Số mốc thời gian (mặc định: 8)')
    create_parser.add_argument('--type', choices=['chronological', 'storyline'], default='chronological', 
                              help='Loại timeline (chronological: theo thời gian, storyline: theo diễn biến)')
    
    # Lệnh tạo timeline với focus
    focus_parser = subparsers.add_parser('focus', help='Tạo timeline với tập trung vào người cụ thể')
    focus_parser.add_argument('--topic', required=True, help='Chủ đề của timeline')
    focus_parser.add_argument('--people', required=True, help='Người cần tập trung (phân cách bằng dấu phẩy)')
    focus_parser.add_argument('--milestones', type=int, default=8, help='Số mốc thời gian (mặc định: 8)')
    
    # Lệnh chỉnh sửa mốc thời gian
    edit_parser = subparsers.add_parser('edit', help='Chỉnh sửa mốc thời gian cụ thể')
    edit_parser.add_argument('--topic', required=True, help='Chủ đề của timeline')
    edit_parser.add_argument('--marker', required=True, help='Đánh dấu mốc cần chỉnh sửa (ví dụ: "**[Ngày 18-5]**: Phát hiện kẹo Kera")')
    edit_parser.add_argument('--content', required=True, help='Nội dung mới cho mốc thời gian')
    
    # Lệnh thêm mốc thời gian mới
    add_parser = subparsers.add_parser('add', help='Thêm mốc thời gian mới')
    add_parser.add_argument('--topic', required=True, help='Chủ đề của timeline')
    add_parser.add_argument('--time', required=True, help='Thời gian của mốc mới (ví dụ: "Ngày 15-6")')
    add_parser.add_argument('--title', required=True, help='Tiêu đề của mốc mới')
    add_parser.add_argument('--content', required=True, help='Nội dung chi tiết của mốc mới')
    
    # Lệnh chỉnh sửa phần cụ thể
    edit_section_parser = subparsers.add_parser('edit-section', help='Chỉnh sửa phần cụ thể của timeline')
    edit_section_parser.add_argument('--topic', required=True, help='Chủ đề của timeline')
    edit_section_parser.add_argument('--section', required=True, help='Phần cần chỉnh sửa (ví dụ: "## Tổng quan")')
    edit_section_parser.add_argument('--content', required=True, help='Nội dung mới cho phần đó')
    edit_section_parser.add_argument('--type', choices=['replace', 'append'], default='replace', 
                                    help='Loại chỉnh sửa (replace: thay thế, append: bổ sung)')
    
    # Lệnh làm mới mốc thời gian với tìm kiếm
    refresh_parser = subparsers.add_parser('refresh', help='Làm mới mốc thời gian bằng tìm kiếm get_big_story')
    refresh_parser.add_argument('--topic', required=True, help='Chủ đề của timeline')
    refresh_parser.add_argument('--time', required=True, help='Thời gian của mốc (ví dụ: "Ngày 15-6")')
    refresh_parser.add_argument('--title', required=True, help='Tiêu đề của mốc')
    refresh_parser.add_argument('--content', default='', help='Nội dung hiện tại của mốc (tùy chọn)')
    
    args = parser.parse_args()
    
    # Khởi tạo timeline generator
    timeline = DirectMCPTimeline()
    
    try:
        if args.command == 'create':
            # Tạo timeline mới
            print(f"Đang tạo timeline cho chủ đề '{args.topic}' với {args.milestones} mốc...")
            result = await timeline.generate_timeline(args.topic, args.milestones, args.type)
            print(f"Đã tạo timeline thành công! Lưu tại: agent_timeline_{args.topic.replace(' ', '_')}.md")
            
        elif args.command == 'focus':
            # Tạo timeline với focus
            people_list = [p.strip() for p in args.people.split(',')]
            print(f"Đang tạo timeline cho '{args.topic}' với tập trung vào {', '.join(people_list)}...")
            result = await timeline.generate_timeline_with_focus(args.topic, people_list, args.milestones)
            print(f"Đã tạo timeline focus thành công! Lưu tại: agent_timeline_{args.topic.replace(' ', '_')}_focus_{people_list[0].replace(' ', '_')}.md")
            
        elif args.command == 'edit':
            # Chỉnh sửa mốc thời gian
            print(f"Đang chỉnh sửa mốc '{args.marker}' trong timeline '{args.topic}'...")
            result = await timeline.edit_milestone(args.topic, args.marker, args.content)
            print("Đã chỉnh sửa thành công!")
            
        elif args.command == 'add':
            # Thêm mốc thời gian mới
            print(f"Đang thêm mốc mới '{args.time}: {args.title}' vào timeline '{args.topic}'...")
            result = await timeline.add_new_milestone(args.topic, args.time, args.title, args.content)
            print("Đã thêm mốc mới thành công!")
            
        elif args.command == 'edit-section':
            # Chỉnh sửa phần cụ thể
            print(f"Đang chỉnh sửa phần '{args.section}' trong timeline '{args.topic}'...")
            result = await timeline.edit_timeline_content(args.topic, args.section, args.content, args.type)
            print("Đã chỉnh sửa thành công!")
            
        elif args.command == 'refresh':
            # Làm mới mốc thời gian với tìm kiếm
            print(f"Đang làm mới mốc '{args.time}: {args.title}' trong timeline '{args.topic}'...")
            new_content = await timeline.refresh_milestone_with_search(
                args.topic, args.time, args.title, args.content
            )
            
            # Cập nhật milestone trong timeline
            marker = f"**[{args.time}]**: {args.title}"
            result = await timeline.edit_milestone(args.topic, marker, new_content)
            print("Đã làm mới và cập nhật mốc thành công!")
            
        else:
            print("Vui lòng chọn một lệnh hợp lệ. Sử dụng --help để xem hướng dẫn.")
    
    except Exception as e:
        print(f"Lỗi: {str(e)}")
    
    finally:
        # Đóng kết nối
        await timeline.close()

if __name__ == "__main__":
    import asyncio
    asyncio.run(main()) 