import asyncio
import json
import os
import re
from typing import Dict, Any, List, Optional, Union
from dotenv import load_dotenv

# LangChain imports cho Agent
from langchain.agents import AgentType, initialize_agent
from langchain.agents.format_scratchpad import format_to_openai_function_messages
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import AgentAction, AgentFinish
from langchain.tools import BaseTool, StructuredTool
# from langchain.pydantic_v1 import BaseModel, Field, create_model
from pydantic import BaseModel, Field, create_model
from langchain.memory import ConversationBufferMemory
from langchain.schema.messages import SystemMessage
from langchain.agents import create_openai_functions_agent
from langchain.agents.agent import AgentExecutor
from send_log_loki import send_log_to_loki
from opentelemetry import trace
from send_trace_to_tempo import tracer
from send_metric_mimir import generate_remote_write_payload, send_metric
# MCP imports 
from mcp.client.streamable_http import streamablehttp_client
from mcp import ClientSession

# Import MCP Logger
from mcp_logger import mcp_logger

# Load environment variables
load_dotenv()

# Get OpenAI API key from environment
OPENAI_API_KEY = ""
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required")

class MCPClientError(Exception):
    """Exception raised for MCP client errors."""
    pass

class MCPClient:
    """Client for interacting with MCP."""
    
    def __init__(self, namespace=None):
        """Initialize the MCP Client."""
        self.namespace = namespace or "http://172.26.33.18:2302/mcp/"
        self.session = None
        self._read_stream = None
        self._write_stream = None
        self._client_context = None
    
    async def connect(self):
        """Establish connection to MCP server."""
        try:
            print(f"Connecting to MCP using namespace: {self.namespace}")
            
            self._client_context = streamablehttp_client(self.namespace)
            self._read_stream, self._write_stream, _ = await self._client_context.__aenter__()
            
            print("Successfully connected to MCP server")
            
            self.session = ClientSession(self._read_stream, self._write_stream)
            await self.session.__aenter__()
            
            print("Initializing MCP session...")
            await self.session.initialize()
            print("MCP session initialized")
            
            return True
        except Exception as e:
            print(f"Error connecting to MCP: {str(e)}")
            if self.session:
                try:
                    await self.session.__aexit__(None, None, None)
                except:
                    pass
                self.session = None
            
            if self._client_context:
                try:
                    await self._client_context.__aexit__(None, None, None)
                except:
                    pass
                self._client_context = None
            
            return False
    
    async def disconnect(self):
        """Close connection to MCP server."""
        try:
            if self.session:
                try:
                    await self.session.__aexit__(None, None, None)
                except Exception as e:
                    print(f"Error when closing session: {str(e)}")
                finally:
                    self.session = None
            
            if self._client_context:
                try:
                    await self._client_context.__aexit__(None, None, None)
                except Exception as e:
                    print(f"Error when closing client context: {str(e)}")
                finally:
                    self._client_context = None
                    
            print("Disconnected from MCP server")
        except Exception as e:
            print(f"Error disconnecting from MCP: {str(e)}")
    
class AgentBasedMCPTimelineIntegration:
    """
    Agent-based Timeline Integration - sử dụng LangChain Agent để tự động quyết định tools
    """
    
    def __init__(self, model_name="gpt-4o", log_dir="agent_timeline_logs"):
        """Initialize the Agent-based MCP Timeline Integration."""
        self.model_name = model_name
        self.log_dir = log_dir
        self.mcp_client = MCPClient()
        
        # Tạo thư mục log nếu chưa tồn tại
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        # Khởi tạo ChatOpenAI
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0.1,
            openai_api_key=OPENAI_API_KEY
        )
        
        # Khởi tạo tools và agent
        self.tools = []
        self.agent = None
        
    async def setup_agent(self):
        """Thiết lập agent với các MCP tools"""
        # Kết nối MCP
        await self.mcp_client.connect()
        
        # Tạo tools từ MCP tự động
        await self._create_tools_from_mcp()
        
        # Tạo agent với tools
        self._create_agent()
    
    async def _create_tools_from_mcp(self):
        """Tự động lấy danh sách tools từ MCP server và tạo LangChain tools"""
        try:
            # Lấy danh sách tools từ MCP server
            tools_response = await self.mcp_client.session.list_tools()
            mcp_tools = tools_response.tools if hasattr(tools_response, 'tools') else []
            
            print(f"Đã tìm thấy {len(mcp_tools)} MCP tools từ server:")
            for tool in mcp_tools:
                print(f"  - {tool.name}: {tool.description}")
            
            # Tạo LangChain tools cho từng MCP tool
            langchain_tools = []
            
            for mcp_tool in mcp_tools:
                # Tạo function để gọi MCP tool
                def create_tool_function(tool_name: str, tool_description: str):
                    async def mcp_tool_function(**kwargs) -> str:
                        """Gọi MCP tool với arguments được cung cấp"""
                        try:
                            print(f"Agent đang gọi MCP tool '{tool_name}' với args: {kwargs}")
                            send_log_to_loki(
                                f"Agent calling MCP tool '{tool_name}' with args: {kwargs}",
                                {"tool_name": tool_name, "args": kwargs}
                            )
                            # Gọi trực tiếp session.call_tool
                            result = await self.mcp_client.session.call_tool(tool_name, kwargs)
                            
                            # Xử lý kết quả trả về từ MCP tool
                            if hasattr(result, 'content') and isinstance(result.content, list):
                                extracted_texts = []
                                for item in result.content:
                                    if hasattr(item, 'text'):
                                        extracted_texts.append(item.text)
                                    elif isinstance(item, str):
                                        if item.startswith("type='text' text='"):
                                            start_idx = item.find("text='") + 6
                                            end_idx = item.rfind("' annotations=")
                                            if start_idx > 5 and end_idx > start_idx:
                                                text_content = item[start_idx:end_idx]
                                                text_content = text_content.replace("\\'", "'").replace("\\\\", "\\")
                                                extracted_texts.append(text_content)
                                            else:
                                                extracted_texts.append(item)
                                        else:
                                            extracted_texts.append(item)
                                    else:
                                        extracted_texts.append(str(item))
                                
                                return "\n".join(extracted_texts)
                            
                            elif isinstance(result, dict):
                                return json.dumps(result, ensure_ascii=False, indent=2)
                            elif hasattr(result, '__dict__'):
                                try:
                                    result_dict = {}
                                    for key in dir(result):
                                        if not key.startswith('_') and not callable(getattr(result, key)):
                                            value = getattr(result, key)
                                            if hasattr(value, 'text'):
                                                result_dict[key] = value.text
                                            elif isinstance(value, (str, int, float, bool, list, dict)):
                                                result_dict[key] = value
                                            else:
                                                result_dict[key] = str(value)
                                    return json.dumps(result_dict, ensure_ascii=False, indent=2)
                                except Exception:
                                    return str(result)  # Fallback if conversion to dict fails
                                else:
                                    return str(result)
                                
                        except Exception as e:
                            send_log_to_loki(
                                f"Error calling MCP tool '{tool_name}': {str(e)}",
                                {"tool_name": tool_name, "error": str(e)}
                            )
                            error_msg = f"Lỗi khi gọi MCP tool '{tool_name}': {str(e)}"
                            print(error_msg)
                            return error_msg
                    
                    return mcp_tool_function
                
                # Tạo LangChain StructuredTool từ MCP tool
                tool_function = create_tool_function(mcp_tool.name, mcp_tool.description)
            
                # Tạo input schema từ MCP tool schema
                input_schema = self._create_input_schema_from_mcp(mcp_tool)
                
                langchain_tool = StructuredTool.from_function(
                    func=tool_function,
                    name=mcp_tool.name,
                    description=mcp_tool.description or f"MCP tool: {mcp_tool.name}",
                    args_schema=input_schema,
                    coroutine=tool_function
                )
                
                langchain_tools.append(langchain_tool)
            
            self.tools = langchain_tools
            print(f"Đã tạo {len(self.tools)} LangChain tools từ MCP server")
                
        except Exception as e:
            error_msg = f"Lỗi khi lấy tools từ MCP server: {str(e)}"
            print(error_msg)
            self.tools = [] # Initialize with empty list on error
    
    def _create_input_schema_from_mcp(self, mcp_tool):
        """Tạo input schema cho LangChain tool từ MCP tool schema"""
        try:
            # Xử lý đặc biệt cho choose_relevant_posts
            if mcp_tool.name == "choose_relevant_posts":
                class PostDict(BaseModel):
                    """PostDict structure cho choose_relevant_posts"""
                    title: Optional[str] = Field(None, description="Tiêu đề bài viết")
                    sapo: Optional[str] = Field(None, description="Sapo/mô tả ngắn bài viết") 
                    publish_date: Optional[str] = Field(None, description="Ngày xuất bản")

                class ChooseRelevantPostsSchema(BaseModel):
                    posts: List[Dict[str, Any]] = Field(description="List các PostDict chứa thông tin posts từ get_big_story")
                    query: str = Field(description="Câu query dùng để đối sánh và lọc posts")
                    top_k: int = Field(3, description="Số lượng posts phù hợp nhất cần trả về")
                
                return ChooseRelevantPostsSchema

            if hasattr(mcp_tool, 'inputSchema') and mcp_tool.inputSchema:
                schema = mcp_tool.inputSchema
                
                fields = {}
                if isinstance(schema, dict) and 'properties' in schema:
                    properties = schema['properties']
                    required_fields = schema.get('required', [])
                    
                    for prop_name, prop_def in properties.items():
                        # Xác định type từ schema
                        prop_type = str  # default
                        
                        if isinstance(prop_def, dict):
                            if prop_def.get('type') == 'string':
                                prop_type = str
                            elif prop_def.get('type') == 'integer':
                                prop_type = int
                            elif prop_def.get('type') == 'number':
                                prop_type = float
                            elif prop_def.get('type') == 'boolean':
                                prop_type = bool
                            elif prop_def.get('type') == 'array':
                                if 'items' in prop_def:
                                    items_def = prop_def['items']
                                    if isinstance(items_def, dict) and '$ref' in items_def:
                                        from typing import List, Dict, Any
                                        prop_type = List[Dict[str, Any]]
                                    else:
                                        prop_type = list
                                else:
                                    prop_type = list
                        
                        # Xử lý default value và description
                        description = prop_def.get('description', prop_def.get('title', f"Parameter {prop_name}"))
                        
                        if prop_name in required_fields:
                            # Required field - không có default value
                            fields[prop_name] = (prop_type, Field(description=description))
                        else:
                            # Optional field - có default value là None
                            fields[prop_name] = (prop_type, Field(None, description=description))
                    
                    if fields:
                        return create_model(f"{mcp_tool.name}Schema", **fields)
            
            # Fallback schema đơn giản
            class SimpleSchema(BaseModel):
                query: str = Field(description="Query hoặc input cho tool")
            
            return SimpleSchema
            
        except Exception as e:
            print(f"Lỗi khi tạo schema cho tool {mcp_tool.name}: {str(e)}")
            # Fallback schema
            class FallbackSchema(BaseModel):
                input: str = Field(description="Input cho tool")
            
            return FallbackSchema
        
    def _create_agent(self):
        """Tạo agent với tools và prompt template"""
        # Tạo system prompt cho agent
        tool_descriptions = "\n".join([f"- {tool.name}: {tool.description}" for tool in self.tools])
        
        system_prompt = f"""Bạn là một trợ lý AI chuyên nghiệp trong việc nghiên cứu và tạo timeline chi tiết cho các sự kiện.

            Nhiệm vụ của bạn:
            1. Phân tích yêu cầu của người dùng về chủ đề timeline, ĐẶC BIỆT LƯU Ý nếu người dùng cung cấp ngày tháng cụ thể.
            2. Tự động quyết định và sử dụng các tools ưu tiên sử dụng tool get_big_story để tìm kiếm thông tin phù hợp để tìm kiếm thông tin.
            3. Thu thập thông tin toàn diện từ nhiều góc độ.
            4. Tổng hợp thông tin thành timeline có cấu trúc chi tiết.

            Các tools có sẵn:
            {tool_descriptions}

            ⚠️ QUY TẮC BẮT BUỘC VỀ CHI TIẾT NỘI DUNG:
            1. Mỗi mốc sự kiện PHẢI có ít nhất 150-200 chữ, bao gồm:
               - THÔNG TIN NỀN (30-40 chữ): Bối cảnh trước khi sự kiện xảy ra
               - DIỄN BIẾN CHI TIẾT (60-80 chữ): Mô tả đầy đủ sự kiện, ai làm gì, ở đâu, như thế nào
               - TÁC ĐỘNG & HẬU QUẢ (40-60 chữ): Ảnh hưởng, phản ứng từ các bên liên quan
               - NGUỒN TIN: Trích dẫn nguồn cụ thể (báo chí/mạng xã hội)

            2. Đối với mỗi mốc:
               - Bổ sung các chi tiết quan trọng, số liệu, dữ kiện cụ thể
               - Thêm trích dẫn từ người trong cuộc hoặc nhân chứng (nếu có)
               - Khi đề cập ý kiến chuyên gia, trích dẫn nguyên văn kèm tên, chức danh
               - TUYỆT ĐỐI KHÔNG viết chung chung, sơ sài

            3. Nếu có ý kiến từ chuyên gia hoặc nguồn đáng tin cậy, luôn:
               - Trích dẫn nguyên văn phát biểu trong ngoặc kép
               - Ghi rõ tên, chức danh của người phát biểu
               - Dẫn nguồn cụ thể (tên báo, ngày xuất bản)

            ⚠️ QUY TẮC BẮT BUỘC - KHÔNG ĐƯỢC VI PHẠM:
            1. **LUÔN LUÔN** gọi "get_big_story" TRƯỚC TIÊN với query của người dùng
            
            LUỒNG THỰC HIỆN BẮT BUỘC:
            Bước 1: Gọi "get_big_story" với query chính của người dùng
            Bước 2: Đánh giá kết quả từ "get_big_story"  
            Bước 4: Tạo timeline từ thông tin đã thu thập với NỘI DUNG CHI TIẾT như yêu cầu ở trên

            TOOLS ĐƯỢC PHÉP SỬ DỤNG:
            ✅ get_big_story (TOOL CHÍNH - PHẢI DÙNG ĐẦU TIÊN)
            ✅ get_celebrity_profile (cho người nổi tiếng)
            ✅ choose_relevant_posts (chỉ khi có ngày tháng từ user)
          
            NHẮC NHỞ: Hãy bắt đầu ngay bằng "get_big_story" với query của người dùng!
            """

        # Tạo prompt template
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=system_prompt),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])

        # Tạo agent với OpenAI Functions API mới
        agent = create_openai_functions_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )

        # Tạo executor với agent
        self.agent = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,
            max_iterations=15,
            early_stopping_method="generate"
        )
    
    async def generate_timeline(self, 
                              user_topic: str, 
                              total_milestones: int = 8, 
                          user_milestones_list: List[str] = None,
                          timeline_type: str = "chronological") -> str:
        """
        Tạo timeline sử dụng agent - hỗ trợ 2 dạng timeline
        
        Args:
            user_topic: Chủ đề cần tạo timeline
            total_milestones: Tổng số mốc thời gian mong muốn
            user_milestones_list: Danh sách các mốc/diễn biến người dùng nhập từ UI
            timeline_type: "chronological" (Dạng 1 - theo thời gian) hoặc "storyline" (Dạng 2 - theo diễn biến)
        """
        
        if not self.agent:
            await self.setup_agent()
        send_metric() 
        # Xử lý các mốc từ input của user
        milestone_context = ""
        user_milestone_details = []
        valid_milestones = []
        
        if user_milestones_list:
            # Lọc bỏ các mốc rỗng và placeholder text
            valid_milestones = [
                milestone.strip() 
                for milestone in user_milestones_list 
                if milestone and milestone.strip() and "Ví dụ:" not in milestone
            ]
            send_log_to_loki(
                f"User provided {len(valid_milestones)} milestones for topic: {user_topic}",
                {"user_topic": user_topic, "milestones_count": len(valid_milestones)}
            
        )
            if valid_milestones:
                milestone_entries = []
                
                # Phân tích và trích xuất thông tin từ mỗi mốc
                for idx, milestone in enumerate(valid_milestones, 1):
                    # Phân tích mốc để trích xuất thời gian và nội dung
                    time_marker = ""
                    content = milestone
                    
                    # Tìm kiếm các định dạng thời gian phổ biến (chỉ cho Dạng 1)
                    if timeline_type == "chronological":
                        time_patterns = [
                            r"(Tháng \d+/\d{4})",  # Tháng 5/2024
                            r"(Ngày \d+/\d+/\d{4})",  # Ngày 15/5/2024
                            r"(\d+/\d+/\d{4})",  # 15/5/2024
                            r"(Năm \d{4})"  # Năm 2024
                        ]
                        
                        for pattern in time_patterns:
                            match = re.search(pattern, milestone)
                            if match:
                                time_marker = match.group(1)
                                # Tách nội dung sau thời gian
                                if ":" in milestone:
                                    content = milestone.split(":", 1)[1].strip()
                                break
                        
                        # Đảm bảo content không trống
                        if not content and ":" in milestone:
                            content = milestone.split(":", 1)[1].strip()
                    
                    # Lưu thông tin chi tiết để dùng trong prompt
                    user_milestone_details.append({
                        "index": idx,
                        "original": milestone,
                        "time_marker": time_marker,
                        "content": content if content else milestone,
                        "has_time": bool(time_marker)
                    })
                    
                    # Format mốc cho prompt
                    milestone_entries.append(f"- {('Mốc' if timeline_type == 'chronological' else 'Diễn biến')} {idx}: {milestone}")
                
                if milestone_entries:
                    send_log_to_loki(
                        f"Formatted {len(milestone_entries)} milestones for topic: {user_topic}",
                        {"user_topic": user_topic, "milestones_count": len(milestone_entries)}
                    )
                    entry_type = "mốc thời gian" if timeline_type == "chronological" else "diễn biến đáng chú ý"
                    milestone_context = f"\n\nCác {entry_type} QUAN TRỌNG từ người dùng (BẮT BUỘC phải có trong timeline):\n" + \
                                      "\n".join(milestone_entries)
                    
                    # Tạo hướng dẫn chi tiết cho từng dạng
                    if timeline_type == "chronological":
                        milestone_detail_instructions = "\n\nHƯỚNG DẪN CHI TIẾT CHO TỪNG MỐC THỜI GIAN:\n"
                        for detail in user_milestone_details:
                            time_instruction = "Giữ nguyên thời gian này" if detail['has_time'] else "TÌM thời gian cụ thể cho sự kiện này từ kết quả tìm kiếm"
                            milestone_detail_instructions += f"""
Mốc {detail['index']}: "{detail['original']}"
- Thời gian: {detail['time_marker'] if detail['has_time'] else 'KHÔNG CÓ - CẦN TÌM'} 
- Hướng dẫn thời gian: {time_instruction}
- Nội dung chính: {detail['content']}
- Yêu cầu: PHẢI đưa mốc này vào timeline, tìm thông tin chi tiết, giữ nguyên ý chính
- CHÚ Ý: Sử dụng CHÍNH XÁC nội dung "{detail['original']}" trong timeline
"""
                    else:
                        milestone_detail_instructions = "\n\nHƯỚNG DẪN CHI TIẾT CHO TỪNG DIỄN BIẾN:\n"
                        for detail in user_milestone_details:
                            milestone_detail_instructions += f"""
Diễn biến {detail['index']}: "{detail['original']}"
- Loại diễn biến: Theo ý chính/góc nhìn quan trọng của sự việc
- Nội dung chính: {detail['content']}
- Yêu cầu: PHẢI đưa diễn biến này vào bài viết, tìm chi tiết từ báo chí, giữ nguyên ý chính
- CHÚ Ý: Sử dụng CHÍNH XÁC tiêu đề "{detail['original']}" làm heading cho diễn biến
"""
                    
                    milestone_context += milestone_detail_instructions
                    
                    # Điều chỉnh tổng số mốc nếu user đã nhập nhiều mốc
                    if len(valid_milestones) > total_milestones:
                        total_milestones = len(valid_milestones)
        
        try:
            timeline_type_name = "Timeline theo thời gian" if timeline_type == "chronological" else "Bài viết theo diễn biến"
            print(f"Agent đang xử lý yêu cầu tạo {timeline_type_name.lower()} cho: {user_topic}")
            print(f"Số {'mốc thời gian' if timeline_type == 'chronological' else 'diễn biến'} từ người dùng: {len(valid_milestones) if user_milestones_list else 0}")
            print(f"Tổng số {'mốc' if timeline_type == 'chronological' else 'diễn biến'} cần có: {total_milestones}")
            
            # Thêm debug info
            if user_milestones_list and valid_milestones:
                entry_type = "mốc" if timeline_type == "chronological" else "diễn biến"
                print(f"Các {entry_type} người dùng đã nhập:")
                for idx, milestone in enumerate(valid_milestones, 1):
                    print(f"  {idx}. {milestone}")
        
            # Tạo query khác nhau cho 2 dạng timeline
            query = ""
            if timeline_type == "chronological":
                # Dạng 1: Timeline theo thời gian
                query = f"""
                NHIỆM VỤ: Tạo timeline chi tiết về chủ đề: "{user_topic}" (DẠNG 1 - THEO THỜI GIAN)
                
                ⚠️ YÊU CẦU NGHIÊM NGẶT - PHẢI TUÂN THEO:
                1. MỖI MỐC người dùng cung cấp PHẢI xuất hiện CHÍNH XÁC trong timeline cuối cùng
                2. Sử dụng NGUYÊN VĂN nội dung mốc người dùng đã cung cấp
                3. Nếu mốc không có thời gian, phải tìm thời gian từ kết quả get_big_story
                4. TUYỆT ĐỐI KHÔNG ĐƯỢC thay đổi nội dung cốt lõi của mốc người dùng
                5. Sắp xếp các mốc theo THỨ TỰ THỜI GIAN
                        6. TUYỆT ĐỐI KHÔNG ĐƯỢC THÊM NĂM vào mốc thời gian nếu nguồn không đề cập cụ thể
                
                QUY TRÌNH XỬ LÝ TỪNG MỐC RIÊNG BIỆT:
                1. Gọi "get_big_story" để tìm thông tin về chủ đề
                        2. Xác định {total_milestones} mốc thời gian quan trọng nhất, bao gồm tất cả mốc người dùng đã cung cấp
                        3. Đối với MỖI MỐC, thực hiện chi tiết hoá riêng biệt:
                           a. Tìm thời gian cụ thể cho mốc (nếu chưa có)
                           b. TUYỆT ĐỐI KHÔNG TỰ THÊM NĂM vào ngày tháng nếu nguồn không nêu rõ. Nếu chỉ thấy "Ngày 18-5" thì KHÔNG được tự thêm năm 2023 hay năm nào khác
                           c. Viết THÔNG TIN NỀN (40-50 chữ) về bối cảnh trước khi sự kiện xảy ra
                           d. Mô tả DIỄN BIẾN CHI TIẾT (80-100 chữ) về sự kiện, ai làm gì, ở đâu, như thế nào
                           e. Phân tích TÁC ĐỘNG & HẬU QUẢ (60-80 chữ) - ảnh hưởng, phản ứng các bên
                           f. Trích dẫn ít nhất 1-2 PHÁT NGÔN từ người liên quan hoặc chuyên gia
                           g. Cung cấp NGUỒN TIN cụ thể (báo chí/mạng xã hội)
                
                ĐỊNH DẠNG TIMELINE:
                        1. Mỗi mốc thời gian có dạng: "**[Thời gian]**: [Tiêu đề]" - trong đó thời gian PHẢI khớp chính xác với nguồn
                        2. Tiếp theo là nội dung chi tiết của mốc đó (ít nhất 200-250 chữ)
                        3. Thêm trích dẫn, con số cụ thể và dẫn chứng
                        
                        CẢNH BÁO VỀ THỜI GIAN:
                        - Khi nguồn chỉ ghi "ngày 18-5" hoặc "chiều 18-5" mà KHÔNG có năm → PHẢI giữ nguyên là "Ngày 18-5" hoặc "Chiều 18-5", KHÔNG được tự thêm năm
                        - Khi nguồn chỉ ghi "tháng 5" mà KHÔNG có năm → PHẢI giữ nguyên là "Tháng 5", KHÔNG được tự thêm năm
                        - CHỈ đưa ra định dạng thời gian ĐẦY ĐỦ (có năm) khi nguồn TIN CHÍNH THỨC đề cập rõ ràng
                        - Nếu không chắc chắn về năm, hãy đề cập rằng "không rõ thời gian cụ thể"
                
                {milestone_context}
                
                       ⚠️ LƯU Ý ĐẶC BIỆT: 
                       1. Mỗi mốc phải được xử lý RIÊNG BIỆT với đầy đủ thông tin
                       2. Phải có các TRÍCH DẪN cụ thể từ người trong cuộc hoặc chuyên gia
                       3. KHÔNG viết chung chung, sơ sài - phải có chi tiết cụ thể
                       4. KHÔNG ĐƯỢC HALLUCINATE thời gian - nếu nguồn không đề cập năm, KHÔNG được tự thêm năm
                
                Hãy bắt đầu bằng cách gọi get_big_story với query: "{user_topic}"
                """
            else:
                # Dạng 2: Timeline theo diễn biến đáng chú ý
                query = f"""
                NHIỆM VỤ: Tạo bài viết theo diễn biến đáng chú ý về chủ đề: "{user_topic}" (DẠNG 2 - THEO DIỄN BIẾN)
                
                ⚠️ YÊU CẦU NGHIÊM NGẶT - PHẢI TUÂN THEO:
                1. MỖI DIỄN BIẾN người dùng cung cấp PHẢI xuất hiện CHÍNH XÁC trong bài viết cuối cùng
                2. Sử dụng NGUYÊN VĂN tên diễn biến người dùng đã cung cấp làm TIÊU ĐỀ CHỮ ĐẬM
                3. LUÔN BẮT ĐẦU bằng phần "Tóm tắt toàn cảnh sự việc" (tool tự tạo)
                4. Các diễn biến được sắp xếp theo MỨC ĐỘ QUAN TRỌNG, không theo thời gian
                5. TUYỆT ĐỐI KHÔNG ĐƯỢC thay đổi nội dung cốt lõi của diễn biến người dùng
                        6. TUYỆT ĐỐI KHÔNG ĐƯỢC THÊM NĂM vào mốc thời gian nếu nguồn không đề cập cụ thể
                
                QUY TRÌNH XỬ LÝ TỪNG DIỄN BIẾN RIÊNG BIỆT:
                1. Gọi "get_big_story" để tìm thông tin tổng quan về chủ đề
                        2. Tạo phần "Tóm tắt toàn cảnh sự việc" từ thông tin tìm được (ít nhất 150 chữ)
                        3. Đối với MỖI DIỄN BIẾN:
                   a. Sử dụng CHÍNH XÁC tên diễn biến làm tiêu đề (in đậm)
                           b. Viết 3-4 đoạn văn chi tiết về diễn biến (tổng ít nhất 200-250 chữ)
                           c. Phân tích sâu nguyên nhân, quá trình, hệ quả
                           d. Trích dẫn ít nhất 1-2 PHÁT NGÔN từ người liên quan hoặc chuyên gia
                           e. Cung cấp NGUỒN TIN cụ thể (báo chí/mạng xã hội)
                           f. Khi đề cập thời gian, KHÔNG TỰ THÊM NĂM nếu nguồn không nêu rõ
                
                ĐỊNH DẠNG BÀI VIẾT:
                **Tóm tắt toàn cảnh sự việc**
                        [3-4 đoạn tóm tắt tổng quan, ít nhất 150 chữ]
                
                **[Tên diễn biến 1 từ người dùng]**
                        [3-4 đoạn chi tiết, ít nhất 200-250 chữ]
                
                **[Tên diễn biến 2 từ người dùng]**
                        [3-4 đoạn chi tiết, ít nhất 200-250 chữ]
                        
                        CẢNH BÁO VỀ THỜI GIAN:
                        - Khi nguồn chỉ ghi "ngày 18-5" hoặc "chiều 18-5" mà KHÔNG có năm → PHẢI giữ nguyên là "Ngày 18-5" hoặc "Chiều 18-5", KHÔNG được tự thêm năm
                        - Khi nguồn chỉ ghi "tháng 5" mà KHÔNG có năm → PHẢI giữ nguyên là "Tháng 5", KHÔNG được tự thêm năm
                        - CHỈ đưa ra định dạng thời gian ĐẦY ĐỦ (có năm) khi nguồn TIN CHÍNH THỨC đề cập rõ ràng
                
                {milestone_context}
                
                       ⚠️ LƯU Ý ĐẶC BIỆT: 
                       1. Mỗi diễn biến phải được xử lý RIÊNG BIỆT với đầy đủ thông tin
                       2. Phải có các TRÍCH DẪN cụ thể từ người trong cuộc hoặc chuyên gia
                       3. KHÔNG viết chung chung, sơ sài - phải có chi tiết cụ thể
                       4. KHÔNG ĐƯỢC HALLUCINATE thời gian - nếu nguồn không đề cập năm, KHÔNG được tự thêm năm
                
                Hãy bắt đầu bằng cách gọi get_big_story với query: "{user_topic}"
                """
            
            milestone_context += query
            
            result = await self.agent.ainvoke({"input": query})
            output = result["output"]
            
            # Kiểm tra xem tất cả các mốc/diễn biến người dùng đã được đưa vào kết quả chưa
            if user_milestone_details:
                # Kiểm tra từng mốc người dùng
                missing_milestones = []
                for detail in user_milestone_details:
                    # Tạo một đoạn văn bản đặc trưng từ mốc gốc
                    original_text = detail['original'].lower()
                    # Loại bỏ dấu câu phổ biến
                    original_text = re.sub(r'[.,!?;:]', '', original_text)
                    
                    # Tạo các từ khóa quan trọng từ mốc (các từ có ý nghĩa)
                    keywords = [word for word in original_text.split() if len(word) > 3 and word not in ['trong', 'ngoài', 'được', 'những', 'nhưng', 'cũng', 'rằng', 'rồi']]
                    
                    # Nếu không đủ từ khóa, sử dụng toàn bộ mốc
                    if len(keywords) < 3:
                        keywords = original_text.split()
                    
                    # Kiểm tra sự xuất hiện của các từ khóa trong output
                    match_count = 0
                    output_lower = output.lower()
                    
                    # Yêu cầu ít nhất 75% số từ khóa xuất hiện liên tiếp nhau
                    required_matches = max(3, int(len(keywords) * 0.75))
                    
                    # Tìm các cụm từ khóa xuất hiện liên tiếp
                    consecutive_matches = 0
                    max_consecutive = 0
                    
                    for keyword in keywords:
                        if keyword in output_lower:
                            match_count += 1
                            consecutive_matches += 1
                            max_consecutive = max(max_consecutive, consecutive_matches)
                        else:
                            consecutive_matches = 0
                    
                    # Kiểm tra xem có đủ số từ khóa xuất hiện và có cụm từ khóa liên tiếp không
                    if match_count < required_matches or max_consecutive < min(3, len(keywords)):
                        missing_milestones.append(detail['original'])
                
                # Nếu có mốc bị thiếu, thêm vào output
                if missing_milestones:
                    entry_type = "mốc" if timeline_type == "chronological" else "diễn biến"
                    error_message = f"\n\n⚠️ LỖI: {timeline_type_name} chưa bao gồm các {entry_type} quan trọng sau:\n"
                    for milestone in missing_milestones:
                        error_message += f"- {milestone}\n"
                    error_message += f"\nCác {entry_type} này PHẢI xuất hiện nguyên văn trong {timeline_type_name.lower()}!"
                    
                    # Tự động thêm các mốc bị thiếu vào cuối
                    if timeline_type == "chronological":
                        error_message += "\n\nTimeline đã được bổ sung các mốc còn thiếu:\n"
                        for i, milestone in enumerate(missing_milestones, 1):
                            error_message += f"\n{len(output.split('**')) + i}. **[Thời gian không xác định]**: {milestone}\n   (Thiếu thông tin chi tiết - cần tìm hiểu thêm)\n"
                    else:
                        error_message += "\n\nBài viết đã được bổ sung các diễn biến còn thiếu:\n"
                        for milestone in missing_milestones:
                            error_message += f"\n**{milestone}**\n(Thiếu thông tin chi tiết - cần tìm hiểu thêm từ các nguồn báo chí)\n"
                    
                    output += error_message
            send_metric() 
            return output
            
        except Exception as e:
           
            send_metric()
            error_msg = f"Lỗi khi tạo {timeline_type_name.lower()} với agent: {str(e)}"
            print(error_msg)
            
            return error_msg

    async def close(self):
        """Đóng kết nối"""
        if self.mcp_client:
            await self.mcp_client.disconnect()

async def create_timeline_by_type(user_topic: str, 
                                 user_input_list: List[str] = None, 
                                 timeline_type: str = "chronological",
                                 total_items: int = 6) -> str:
    """
    Hàm tiện ích để tạo timeline theo dạng cụ thể
    
    Args:
        user_topic: Chủ đề cần tạo timeline
        user_input_list: Danh sách input từ người dùng (mốc thời gian hoặc diễn biến)
        timeline_type: "chronological" hoặc "storyline" 
        total_items: Tổng số mốc/diễn biến mong muốn
    
    Returns:
        str: Timeline hoặc bài viết được tạo
    """
    integration = AgentBasedMCPTimelineIntegration()
    
    try:
        result = await integration.generate_timeline(
            user_topic=user_topic,
            total_milestones=total_items,
            user_milestones_list=user_input_list,
            timeline_type=timeline_type
        )
        return result
    finally:
        await integration.close()

def get_timeline_type_info():
    """Trả về thông tin về 2 dạng timeline"""
    return {
        "chronological": {
            "name": "Dạng 1 - Timeline theo thời gian",
            "description": "Phù hợp với sự kiện kéo dài, có mốc thời gian cụ thể",
            "input_type": "mốc thời gian",
            "input_format": "Có thể bao gồm thời gian (VD: 'Tháng 5/2022: Sự kiện X') hoặc chỉ nội dung",
            "output_format": "Timeline với mốc thời gian được sắp xếp theo thứ tự thời gian",
            "example_topic": "Cuộc khủng hoảng Bitcoin 2022",
            "example_inputs": [
                "Tháng 5/2022: Sụp đổ của Terra Luna",
                "Tháng 11/2022: Phá sản FTX",
                "Khủng hoảng thanh khoản crypto"
            ]
        },
        "storyline": {
            "name": "Dạng 2 - Bài viết theo diễn biến đáng chú ý",
            "description": "Phù hợp với sự kiện ngắn hạn, tập trung vào các góc nhìn quan trọng",
            "input_type": "diễn biến đáng chú ý",
            "input_format": "Tên diễn biến/góc nhìn (VD: 'Thiệt hại nghiêm trọng và công tác cứu hộ')",
            "output_format": "Bài viết có cấu trúc: Tóm tắt toàn cảnh + các diễn biến chi tiết",
            "example_topic": "Tai nạn máy bay tại Hàn Quốc",
            "example_inputs": [
                "Thiệt hại nghiêm trọng và công tác cứu hộ ban đầu",
                "Những tranh cãi về nguyên nhân tai nạn",
                "Phản ứng của hãng hàng không và chính phủ"
            ]
        }
    }

# Example usage với agent-based approach
async def example_usage():
    """Demo sử dụng agent-based timeline generation - cả 2 dạng"""
    integration = AgentBasedMCPTimelineIntegration()
    
    print("="*80)
    print("CHỌN DẠNG TIMELINE:")
    print("1. Dạng 1 - Timeline theo thời gian (cho sự kiện kéo dài)")
    print("2. Dạng 2 - Timeline theo diễn biến đáng chú ý (cho sự kiện ngắn hạn)")
    print("="*80)
    
    # Demo Dạng 1 - Timeline theo thời gian
    print(f"\n=== DEMO DẠNG 1: TIMELINE THEO THỜI GIAN ===")
    user_topic_1 = "Cuộc khủng hoảng Bitcoin 2022"
    user_milestones_1 = [
        "Tháng 5/2022: Sụp đổ của Terra Luna",
        "Tháng 11/2022: Phá sản FTX", 
        "Khủng hoảng thanh khoản crypto",
        "Phản ứng của thị trường tài chính"
    ]
    
    print(f"Chủ đề: {user_topic_1}")
    print(f"Mốc thời gian gợi ý: {user_milestones_1}")
    print("="*60)
    
    result_1 = await integration.generate_timeline(
        user_topic=user_topic_1,
        total_milestones=6,
        user_milestones_list=user_milestones_1,
        timeline_type="chronological"
    )
    
    print("\n=== TIMELINE CHI TIẾT (DẠNG 1 - THEO THỜI GIAN) ===\n")
    print(result_1)
    
    # Lưu kết quả Dạng 1
    with open("timeline_dang1_theoThoiGian.txt", "w", encoding="utf-8") as f:
        f.write(result_1)
    print(f"\n=== Dạng 1 đã được lưu vào: timeline_dang1_theoThoiGian.txt ===")
    
    print("\n" + "="*80)
    
    # Demo Dạng 2 - Timeline theo diễn biến đáng chú ý
    print(f"\n=== DEMO DẠNG 2: BÀI VIẾT THEO DIỄN BIẾN ĐÁNG CHÚ Ý ===")
    user_topic_2 = "Toàn cảnh tai nạn máy bay thảm khốc tại Hàn Quốc: 6 phút định mệnh cướp đi mạng sống của 179 người"
    user_storylines_2 = [
        "Thiệt hại nghiêm trọng và công tác cứu hộ ban đầu",
        "Những tranh cãi về nguyên nhân tai nạn",
        "Hãng hàng không Jeju Air và Boeing lên tiếng về vụ việc, Hàn Quốc tuyên bố quốc tang"
    ]
    
    print(f"Chủ đề: {user_topic_2}")
    print(f"Diễn biến đáng chú ý: {user_storylines_2}")
    print("="*60)
    
    result_2 = await integration.generate_timeline(
        user_topic=user_topic_2,
        total_milestones=4,  # Ít hơn vì là diễn biến chính
        user_milestones_list=user_storylines_2,
        timeline_type="storyline"
    )
    
    print("\n=== BÀI VIẾT CHI TIẾT (DẠNG 2 - THEO DIỄN BIẾN) ===\n")
    print(result_2)
    
    # Lưu kết quả Dạng 2
    with open("timeline_dang2_theoDienBien.txt", "w", encoding="utf-8") as f:
        f.write(result_2)
    print(f"\n=== Dạng 2 đã được lưu vào: timeline_dang2_theoDienBien.txt ===")
    
    print("\n" + "="*80)
    print("DEMO HOÀN THÀNH - Đã tạo thành công cả 2 dạng timeline!")
    print("Dạng 1: Timeline theo thời gian (chronological)")
    print("Dạng 2: Bài viết theo diễn biến đáng chú ý (storyline)")
    print("="*80)
    
    # Đóng kết nối
    await integration.close()

def create_timeline_from_mcp_results(
    mcp_results: list, 
    timeline_type: str = "chronological",
    show_summary: bool = True,
    extra_instructions: str = ""
) -> str:
    """
    Tạo timeline từ kết quả MCP
    
    Args:
        mcp_results: Danh sách kết quả từ MCP
        timeline_type: Loại timeline ("chronological" hoặc "storyline")
        show_summary: Có hiện tóm tắt hay không
        extra_instructions: Hướng dẫn bổ sung
        
    Returns:
        Timeline dạng chuỗi
    """
    # Chuẩn bị hướng dẫn cho LLM
    if timeline_type == "chronological":
        system_prompt = """Tạo timeline về chủ đề được cung cấp với các mốc sự kiện theo thứ tự thời gian.

Format của timeline:
```
# Timeline sự kiện: [CHỦ ĐỀ]

## Tổng quan
[Tóm tắt ngắn gọn về timeline này nếu được yêu cầu]

## Các mốc thời gian quan trọng

**[THỜI GIAN]**: [TIÊU ĐỀ]
[NỘI DUNG CHI TIẾT]

**[THỜI GIAN]**: [TIÊU ĐỀ]
[NỘI DUNG CHI TIẾT]

...
```

YÊU CẦU QUAN TRỌNG:
1. Mỗi mốc thời gian phải có NỘI DUNG CHI TIẾT dài ít nhất 200-250 ký tự, chia thành các phần:
   - THÔNG TIN NỀN: Bối cảnh trước khi sự kiện xảy ra
   - DIỄN BIẾN CHI TIẾT: Mô tả đầy đủ sự kiện với các thông tin cụ thể
   - TÁC ĐỘNG & HẬU QUẢ: Phân tích ảnh hưởng của sự kiện
   - NGUỒN TIN: Trích dẫn nguồn cụ thể (báo chí/mạng xã hội), BẮT BUỘC có tên báo cụ thể

2. Bổ sung các yếu tố sau để làm phong phú nội dung:
   - Số liệu, dữ kiện chính xác
   - Trích dẫn phát ngôn từ người liên quan
   - Ý kiến chuyên gia với tên và chức danh cụ thể
   - Thông tin về bối cảnh và hậu quả

3. ĐẶC BIỆT CHÚ Ý:
   - Mỗi mốc PHẢI CÓ ít nhất 1 trích dẫn từ người liên quan hoặc chuyên gia
   - TUYỆT ĐỐI KHÔNG TỰ THÊM NĂM vào các mốc thời gian nếu không có thông tin chính xác
   - Nếu thông tin chỉ ghi "ngày 18-5" hoặc "tháng 5" mà không có năm, KHÔNG được tự thêm năm
   - PHẢI ghi rõ nguồn tham khảo cho mỗi mốc thời gian, với tên báo cụ thể
"""
    else:  # storyline
        system_prompt = """Tạo bài viết về chủ đề được cung cấp với các diễn biến quan trọng, không nhất thiết theo thứ tự thời gian.

Format của bài viết:
```
# [CHỦ ĐỀ]

## Tổng quan
[Tóm tắt toàn cảnh sự việc nếu được yêu cầu]

## Các diễn biến quan trọng

**[TIÊU ĐỀ DIỄN BIẾN 1]**
[NỘI DUNG CHI TIẾT]

**[TIÊU ĐỀ DIỄN BIẾN 2]**
[NỘI DUNG CHI TIẾT]

...
```

YÊU CẦU QUAN TRỌNG:
1. Mỗi diễn biến phải có NỘI DUNG CHI TIẾT dài ít nhất 200-250 ký tự, với:
   - Giới thiệu tổng quan về diễn biến
   - Chi tiết và phân tích sâu
   - Đánh giá tác động và ý nghĩa

2. Bổ sung các yếu tố sau để làm phong phú nội dung:
   - Số liệu, dữ kiện chính xác
   - Trích dẫn phát ngôn từ người liên quan
   - Ý kiến chuyên gia với tên và chức danh cụ thể
   - Thông tin về nguyên nhân và hậu quả

3. ĐẶC BIỆT CHÚ Ý:
   - Mỗi diễn biến PHẢI CÓ ít nhất 1 trích dẫn từ người liên quan hoặc chuyên gia
   - TUYỆT ĐỐI KHÔNG TỰ THÊM NĂM vào các mốc thời gian nếu không có thông tin chính xác
   - Nếu thông tin chỉ ghi "ngày 18-5" hoặc "tháng 5" mà không có năm, KHÔNG được tự thêm năm
   - PHẢI ghi rõ nguồn tham khảo cho mỗi diễn biến, với tên báo cụ thể
"""

    # Chuẩn bị dữ liệu đầu vào
    topic = mcp_results[0].get("query", "")
    
    # Tạo chuỗi kết quả từ MCP
    context = "\n\n".join([r.get("content", "") for r in mcp_results if r.get("content")])
    
    # Tạo prompt cho user
    if show_summary:
        summary_instruction = "Tạo thêm phần tóm tắt tổng quan ngắn gọn về chủ đề. "
    else:
        summary_instruction = ""
    
    user_prompt = f"""Tạo {timeline_type == 'chronological' and 'timeline' or 'bài viết'} về chủ đề: "{topic}"

{summary_instruction}

Sử dụng thông tin từ các nguồn sau:

{context}

{extra_instructions}

LƯU Ý ĐẶC BIỆT:
1. KHÔNG TỰ THÊM NĂM vào các mốc thời gian, chỉ sử dụng định dạng thời gian có trong nguồn
2. Mỗi mốc thời gian/diễn biến PHẢI có ít nhất 1 trích dẫn từ người liên quan/chuyên gia
3. PHẢI ghi rõ nguồn tham khảo cho mỗi mốc, với tên báo cụ thể (Tuổi Trẻ, VnExpress, v.v.)
4. Đảm bảo nội dung chi tiết, trung thực và khách quan
5. Dựa hoàn toàn vào thông tin từ nguồn, không thêm thông tin không có trong nguồn
"""

    # Gọi LLM để tạo timeline
    llm = get_langchain_chat_model()
    
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ])
    
    timeline = response.content
    
    # Hậu xử lý để loại bỏ các năm không có trong nguồn gốc và đảm bảo có nguồn tham khảo
    timeline = post_process_timeline(timeline)
    
    return timeline

def get_langchain_chat_model():
    """
    Trả về langchain chat model được cấu hình sẵn
    """
    openai_api_key = os.environ.get("OPENAI_API_KEY")
    
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY không được cung cấp trong environment")
    
    llm = ChatOpenAI(
        temperature=0.1,
        openai_api_key=openai_api_key,
        model_name="gpt-4-turbo-preview",
        max_tokens=4000
    )
    return llm

class BrowserTool:
    """
    Công cụ giả lập trình duyệt để tìm kiếm thông tin
    """
    def __init__(self):
        self.llm = get_langchain_chat_model()
    
    async def asearch(self, query: str) -> str:
        """
        Giả lập tìm kiếm với trình duyệt
        
        Args:
            query: Từ khóa tìm kiếm
            
        Returns:
            Kết quả tìm kiếm giả lập
        """
        # Ở đây chúng ta tạo một kết quả tìm kiếm giả lập
        search_result = f"""Kết quả tìm kiếm cho: "{query}"
        
        [1] Báo Tuổi Trẻ - Tìm thấy nhiều thông tin liên quan đến "{query}"
        Đường dẫn: https://tuoitre.vn
        Mô tả: Các bài viết về chủ đề này trên báo Tuổi Trẻ
        
        [2] VnExpress - Thông tin chi tiết về "{query}"
        Đường dẫn: https://vnexpress.net
        Mô tả: Nhiều bài phân tích, đánh giá và tin tức về chủ đề.
        
        [3] Báo Thanh Niên - Tổng hợp tin tức về "{query}"
        Đường dẫn: https://thanhnien.vn
        Mô tả: Các bài viết liên quan đến chủ đề trên báo Thanh Niên
        """
        
        # Yêu cầu LLM giả lập sinh kết quả tìm kiếm
        try:
            # Chỉ giả lập nếu là môi trường development
            mock_search_prompt = f"""Bạn là một công cụ giả lập kết quả tìm kiếm. Hãy giả lập kết quả tìm kiếm chi tiết cho từ khóa: "{query}"

Kết quả giả lập nên có các thông tin sau:
1. 3-5 kết quả tìm kiếm, mỗi kết quả có: tiêu đề, mô tả ngắn, URL (giả)
2. Thông tin về thời gian, địa điểm, sự kiện liên quan đến từ khóa
3. Số liệu, thống kê, trích dẫn (giả) từ các chuyên gia hoặc nhân vật liên quan
4. Các mốc thời gian quan trọng (nếu có) liên quan đến chủ đề

Hãy tạo kết quả giả lập trông giống như kết quả tìm kiếm thực tế, với thông tin hợp lý.
LƯU Ý: KHÔNG ĐƯỢC TỰ THÊM NĂM vào các mốc thời gian, chỉ sử dụng định dạng "ngày XX-XX" hoặc "tháng XX" nếu không có thông tin về năm.
"""
            
            response = await self.llm.ainvoke([
                {"role": "system", "content": "Bạn là công cụ giả lập kết quả tìm kiếm, sinh kết quả tìm kiếm chi tiết cho người dùng."},
                {"role": "user", "content": mock_search_prompt}
            ])
            
            return response.content
            
        except Exception as e:
            # Trả về kết quả mặc định nếu có lỗi
            return search_result

def get_browser_tool():
    """
    Trả về browser tool được cấu hình sẵn
    """
    return BrowserTool()

if __name__ == "__main__":
    # Chạy demo với agent-based approach
    asyncio.run(example_usage()) 