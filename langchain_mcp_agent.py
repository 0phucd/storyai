import asyncio
import json
import os
from typing import Dict, Any, List, Optional, Union, TypedDict
from datetime import datetime
from dotenv import load_dotenv
import re

# LangChain imports cho Agent
from langchain.agents import AgentType, initialize_agent, AgentExecutor
from langchain.agents.format_scratchpad import format_to_openai_function_messages
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import AgentAction, AgentFinish
from langchain.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field
from langchain.memory import ConversationBufferMemory
from langchain.schema.messages import SystemMessage
from send_metric_mimir import send_metric
from send_log_loki import send_log_to_loki
from opentelemetry import trace
from send_trace_to_tempo import tracer
import urllib3
# Import MCP client
from mcp_timeline_integration import MCPClient

# Thay đổi import để phù hợp với cấu trúc thư mục
try:
    from shared.browser_tool import get_browser_tool
    from shared.llm import get_langchain_chat_model
except ModuleNotFoundError:
    # Fallback to local imports
    from mcp_timeline_integration import get_langchain_chat_model, get_browser_tool

from timeline_post_processing import post_process_timeline

# Load environment variables
load_dotenv()

# Check required environment variables
OPENAI_API_KEY =""
# OPENAI_API_KEY = ""
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required")

class TimelineQuery(BaseModel):
    """Input schema cho timeline query"""
    topic: str = Field(description="Chủ đề cần tìm hiểu để tạo timeline")
    additional_context: str = Field(default="", description="Thông tin bổ sung về chủ đề")

class PostDict(TypedDict):
    """TypedDict representation of a Post for MCP compatibility"""
    title: Optional[str]
    sapo: Optional[str]
    publish_date: Optional[datetime]

class MCPTimelineAgent:
    """
    LangChain Agent sử dụng MCP tools để tự động quyết định cách tìm thông tin
    """
    
    def __init__(self, model_name="gpt-4o", log_dir="agent_logs"):
        """
        Khởi tạo agent với model và logging
        """
        self.model_name = model_name
        self.log_dir = log_dir
        self.mcp_client = MCPClient(namespace="http://172.26.33.18:2302/mcp/")
        
        # Tạo thư mục log nếu chưa tồn tại
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        # Khởi tạo ChatOpenAI
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0.1,
            openai_api_key=OPENAI_API_KEY
        )
        
        # Khởi tạo tools
        self.tools = []
        self.agent = None
        
    async def setup_agent(self):
        """
        Thiết lập agent với các MCP tools
        """
        # Kết nối MCP
        await self.mcp_client.connect()
        
        # Tạo tools từ MCP
        await self._create_tools_from_mcp()
        
        # Tạo agent với tools
        self._create_agent()
        
    async def _create_tools_from_mcp(self):
        """
        Tự động lấy danh sách tools từ MCP server và tạo LangChain tools tương ứng
        """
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
                # Kiểm tra nếu là tool choose_relevant_posts để xử lý đặc biệt
                if mcp_tool.name == "choose_relevant_posts":
                    # Tạo function đặc biệt cho choose_relevant_posts
                    async def choose_relevant_posts_function(query: str, top_k: int = 5) -> str:
                        """Tìm kiếm bài viết liên quan đến query"""
                        try:
                            # Lấy danh sách posts trước (có thể từ một tool khác hoặc tạo danh sách rỗng)
                            # Hiện tại để đơn giản, chúng ta sẽ gọi get_posts trước nếu có
                            try:
                                posts_result = await self.mcp_client.session.call_tool("get_posts", {})
                                posts = posts_result.posts if hasattr(posts_result, 'posts') else []
                            except Exception:
                                # Nếu không có tool get_posts, tạo danh sách rỗng
                                posts = []
                            
                            print(f"Tìm kiếm với query: {query}, top_k: {top_k}, posts: {len(posts)}")
                            
                            # Gọi choose_relevant_posts với posts đã lấy được
                            result = await self.mcp_client.session.call_tool(
                                "choose_relevant_posts", 
                                {
                                    "posts": posts,
                                    "query": query,
                                    "top_k": top_k
                                }
                            )
                            
                            # Xử lý kết quả
                            if hasattr(result, 'relevant_posts') and result.relevant_posts:
                                # Tạo output dễ đọc
                                output = []
                                for post in result.relevant_posts:
                                    post_info = {}
                                    if hasattr(post, 'title'):
                                        post_info['title'] = post.title
                                    if hasattr(post, 'sapo'):
                                        post_info['sapo'] = post.sapo
                                    if hasattr(post, 'content'):
                                        post_info['content'] = post.content
                                    if hasattr(post, 'publish_date'):
                                        post_info['publish_date'] = str(post.publish_date)
                                        
                                    # Xử lý image_url - kiểm tra các dạng trường khác nhau
                                    image_url = None
                                    
                                    # Kiểm tra các tên trường có thể có của image_url
                                    if hasattr(post, 'image_url'):
                                        image_url = post.image_url
                                        print(f"[DEBUG] Tìm thấy image_url: {image_url}")
                                    elif hasattr(post, 'imageUrl'):
                                        image_url = post.imageUrl
                                        print(f"[DEBUG] Tìm thấy imageUrl: {image_url}")
                                    elif hasattr(post, 'imageURL'):
                                        image_url = post.imageURL
                                        print(f"[DEBUG] Tìm thấy imageURL: {image_url}")
                                    elif hasattr(post, 'image'):
                                        image_url = post.image
                                        print(f"[DEBUG] Tìm thấy image: {image_url}")
                                    
                                    # Kiểm tra trong thuộc tính thêm
                                    if not image_url and hasattr(post, 'extra') and post.extra:
                                        extra = post.extra
                                        if hasattr(extra, 'image_url'):
                                            image_url = extra.image_url
                                            print(f"[DEBUG] Tìm thấy extra.image_url: {image_url}")
                                        elif hasattr(extra, 'imageUrl'):
                                            image_url = extra.imageUrl
                                            print(f"[DEBUG] Tìm thấy extra.imageUrl: {image_url}")
                                        elif hasattr(extra, 'image'):
                                            image_url = extra.image
                                            print(f"[DEBUG] Tìm thấy extra.image: {image_url}")
                                    
                                    # Tìm kiếm trong nội dung nếu là string
                                    if not image_url and hasattr(post, 'content') and isinstance(post.content, str):
                                        # Tìm URL hình ảnh có đuôi phổ biến
                                        image_matches = re.findall(r'(https?://\S+\.(?:jpg|jpeg|png|gif))', post.content)
                                        if image_matches:
                                            image_url = image_matches[0]
                                            print(f"[DEBUG] Tìm thấy URL hình ảnh trong content: {image_url}")
                                            
                                            # Tìm theo pattern JSON
                                            image_pattern = r'"image(?:_url|Url|URL)?"\s*:\s*"(https?://\S+)"'
                                            image_matches = re.findall(image_pattern, post.content)
                                            if image_matches:
                                                image_url = image_matches[0]
                                                print(f"[DEBUG] Tìm thấy URL hình ảnh theo pattern JSON: {image_url}")
                                    
                                    # In ra tất cả thuộc tính của post để debug
                                    print(f"[DEBUG] Tất cả thuộc tính của post:")
                                    for attr_name in dir(post):
                                        if not attr_name.startswith('_') and not callable(getattr(post, attr_name)):
                                            attr_value = getattr(post, attr_name)
                                            attr_preview = str(attr_value)[:50] + "..." if len(str(attr_value)) > 50 else attr_value
                                            print(f"[DEBUG] - {attr_name}: {attr_preview}")
                                    
                                    # Thêm image_url vào post_info nếu tìm thấy
                                    if image_url:
                                        post_info['image_url'] = image_url
                                    
                                    output.append(post_info)
                                return json.dumps(output, ensure_ascii=False, indent=2)
                            else:
                                return "Không tìm thấy bài viết nào phù hợp với query."
                        except Exception as e:
                            error_msg = f"Lỗi khi gọi choose_relevant_posts: {str(e)}"
                            print(error_msg)
                            return error_msg
                    
                    # Tạo schema đơn giản cho choose_relevant_posts
                    class ChooseRelevantPostsSchema(BaseModel):
                        query: str = Field(description="Query tìm kiếm bài viết")
                        top_k: int = Field(default=5, description="Số lượng bài viết trả về")
                    
                    # Tạo tool từ function
                    tool = StructuredTool.from_function(
                        func=choose_relevant_posts_function,
                        name="search_posts",  # Đổi tên để tránh xung đột
                        description="Tìm kiếm bài viết liên quan đến query đã cho",
                        args_schema=ChooseRelevantPostsSchema,
                        coroutine=choose_relevant_posts_function
                    )
                    
                    langchain_tools.append(tool)
                    continue
                
                # Xử lý các tool khác như bình thường
                # Tạo function để gọi MCP tool với closure fix
                def create_tool_function(tool_name: str, tool_description: str):
                    async def mcp_tool_function(**kwargs) -> str:
                        """Gọi MCP tool với arguments được cung cấp"""
                        try:
                          
                            print(f"Agent đang gọi MCP tool '{tool_name}' với args: {kwargs}")
                            send_log_to_loki(
                                f"Đang gọi MCP tool '{tool_name}' với args: {kwargs}",
                                {"tool_name": tool_name, "args": str(kwargs)}
                            )
                            # Gọi trực tiếp session.call_tool để tránh logging issue
                            result = await self.mcp_client.session.call_tool(tool_name, kwargs)
                
                            # Xử lý kết quả trả về từ MCP tool
                            if hasattr(result, 'content') and isinstance(result.content, list):
                                # Trích xuất text từ content - từ log ta thấy content chứa strings với định dạng đặc biệt
                                extracted_texts = []
                                for item in result.content:
                                    if hasattr(item, 'text'):
                                        # Đây là TextContent object, lấy text trực tiếp
                                        extracted_texts.append(item.text)
                                    elif isinstance(item, str):
                                        # Xử lý string có định dạng "type='text' text='...' annotations=None"
                                        if item.startswith("type='text' text='"):
                                            # Trích xuất phần text trong dấu ngoặc đơn
                                            start_idx = item.find("text='") + 6
                                            end_idx = item.rfind("' annotations=")
                                            if start_idx > 5 and end_idx > start_idx:
                                                text_content = item[start_idx:end_idx]
                                                # Decode escaped characters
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
                                # Nếu là object, cố gắng chuyển thành dict
                                try:
                                    result_dict = {}
                                    for key in dir(result):
                                        if not key.startswith('_') and not callable(getattr(result, key)):
                                            value = getattr(result, key)
                                            # Xử lý TextContent objects
                                            if hasattr(value, 'text'):
                                                result_dict[key] = value.text
                                            elif isinstance(value, (str, int, float, bool, list, dict)):
                                                result_dict[key] = value
                                            else:
                                                result_dict[key] = str(value)
                                    return json.dumps(result_dict, ensure_ascii=False, indent=2)
                                except Exception:
                                    # Fallback if conversion to dict fails
                                    return str(result)
                            else:
                                return str(result)
                
                        except Exception as e:
                            send_log_to_loki(
                                f"Lỗi khi gọi MCP tool '{tool_name}': {str(e)}",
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
            
            # Thêm tools tìm kiếm thông tin tổng hợp
            async def search_info_function(query: str) -> str:
                """Tìm kiếm thông tin tổng hợp từ nhiều nguồn"""
                try:
                    print(f"Tìm kiếm thông tin tổng hợp với query: {query}")
                    
                    # Trước tiên thử dùng get_big_story nếu có
                    try:
                        big_story_result = await self.mcp_client.session.call_tool(
                            "get_big_story", 
                            {
                                "query": query
                            }
                        )
                        
                        if hasattr(big_story_result, 'content') and big_story_result.content:
                            return str(big_story_result.content)
                    except Exception as e:
                        print(f"Không thể gọi get_big_story: {str(e)}")
                    
                    # Nếu không có get_big_story, thử dùng search_posts
                    try:
                        # Xử lý như ở trên với choose_relevant_posts
                        posts_result = await self.mcp_client.session.call_tool("get_posts", {})
                        posts = posts_result.posts if hasattr(posts_result, 'posts') else []
                        
                        result = await self.mcp_client.session.call_tool(
                            "choose_relevant_posts", 
                            {
                                "posts": posts,
                                "query": query,
                                "top_k": 5
                            }
                        )
                        
                        if hasattr(result, 'relevant_posts') and result.relevant_posts:
                            output_texts = []
                            for post in result.relevant_posts:
                                post_text = ""
                                if hasattr(post, 'title'):
                                    post_text += f"Tiêu đề: {post.title}\n"
                                if hasattr(post, 'sapo'):
                                    post_text += f"Tóm tắt: {post.sapo}\n"
                                if hasattr(post, 'content'):
                                    post_text += f"Nội dung: {post.content}\n"
                                if hasattr(post, 'image_url') and post.image_url:
                                    post_text += f"Hình ảnh: {post.image_url}\n"
                                    print(f"[MCP_RESPONSE] Đã tìm thấy image_url từ MCP: {post.image_url}")
                                    print(f"[MCP_RESPONSE] Chi tiết bài viết: Tiêu đề: {getattr(post, 'title', 'Không có tiêu đề')}")
                                    if hasattr(post, 'url'):
                                        print(f"[MCP_RESPONSE] URL: {post.url}")
                                else:
                                    print(f"[MCP_RESPONSE] Không tìm thấy image_url trong post: {getattr(post, 'title', 'Không có tiêu đề')}")
                                    # In ra các thuộc tính của post để debug
                                    print(f"[MCP_RESPONSE] Các thuộc tính của post:")
                                    for attr_name in dir(post):
                                        if not attr_name.startswith('_') and not callable(getattr(post, attr_name)):
                                            attr_value = getattr(post, attr_name)
                                            attr_preview = str(attr_value)[:50] + "..." if len(str(attr_value)) > 50 else attr_value
                                            print(f"[MCP_RESPONSE] - {attr_name}: {attr_preview}")
                                output_texts.append(post_text)
                            return "\n\n".join(output_texts)
                    except Exception as e:
                        print(f"Không thể tìm kiếm posts: {str(e)}")
                    
                    return f"Không tìm thấy thông tin cho '{query}'"
                except Exception as e:
                    error_msg = f"Lỗi khi tìm kiếm thông tin: {str(e)}"
                    print(error_msg)
                    return error_msg
            
            # Tạo schema cho search_info
            class SearchInfoSchema(BaseModel):
                query: str = Field(description="Query tìm kiếm thông tin")
            
            # Tạo tool tìm kiếm thông tin tổng hợp
            search_info_tool = StructuredTool.from_function(
                func=search_info_function,
                name="search_information",
                description="Tìm kiếm thông tin tổng hợp từ nhiều nguồn về chủ đề được cung cấp",
                args_schema=SearchInfoSchema,
                coroutine=search_info_function
            )
            
            langchain_tools.append(search_info_tool)
            
            self.tools = langchain_tools
            print(f"Đã tạo {len(self.tools)} LangChain tools từ MCP server")
            
        except Exception as e:
            error_msg = f"Lỗi khi lấy tools từ MCP server: {str(e)}"
            print(error_msg)
            # Fallback: tạo một tool mặc định nếu không lấy được từ MCP
            self.tools = self._create_fallback_tools()
    
    def _create_input_schema_from_mcp(self, mcp_tool):
        """
        Tạo input schema cho LangChain tool từ MCP tool schema
        """
        try:
            # Import create_model here to avoid import issues
            from pydantic import create_model
            from typing import List as TypingList  # Add explicit import to avoid scope issues
            
            # Nếu MCP tool có inputSchema, sử dụng nó
            if hasattr(mcp_tool, 'inputSchema') and mcp_tool.inputSchema:
                schema = mcp_tool.inputSchema
                
                fields = {}
                if hasattr(schema, 'properties') and schema.properties:
                    for prop_name, prop_def in schema.properties.items():
                        # Xác định type từ schema
                        prop_type = str  # default
                        if hasattr(prop_def, 'type'):
                            if prop_def.type == 'string':
                                prop_type = str
                            elif prop_def.type == 'integer':
                                prop_type = int
                            elif prop_def.type == 'number':
                                prop_type = float
                            elif prop_def.type == 'boolean':
                                prop_type = bool
                            elif prop_def.type == 'array':
                                # Handle array type with appropriate item type
                                item_type = str  # default for array items
                                if hasattr(prop_def, 'items') and hasattr(prop_def.items, 'type'):
                                    if prop_def.items.type == 'string':
                                        item_type = str
                                    elif prop_def.items.type == 'integer':
                                        item_type = int
                                    elif prop_def.items.type == 'number':
                                        item_type = float
                                    elif prop_def.items.type == 'boolean':
                                        item_type = bool
                                prop_type = TypingList[item_type]  # Use TypingList instead of List
                        
                        # Tạo Field với description
                        description = getattr(prop_def, 'description', f"Parameter {prop_name}")
                        fields[prop_name] = (prop_type, Field(description=description))
                    
                if fields:
                    return create_model(f"{mcp_tool.name}Schema", **fields)
            
            # Fallback: schema đơn giản với query parameter
            class SimpleSchema(BaseModel):
                query: str = Field(description="Query hoặc input cho tool")
            
            return SimpleSchema
            
        except Exception as e:
            print(f"Lỗi khi tạo schema cho tool {mcp_tool.name}: {str(e)}")
            # Fallback schema
            class FallbackSchema(BaseModel):
                input: str = Field(description="Input cho tool")
            
            return FallbackSchema
    
    def _create_fallback_tools(self):
        """
        Tạo tools mặc định nếu không thể lấy từ MCP server
        """
        async def fallback_search(query: str) -> str:
            """Tool tìm kiếm mặc định"""
            try:
                result = await self.mcp_client.get_big_story(query)
                return json.dumps(result, ensure_ascii=False, indent=2)
            except Exception as e:
                return f"Lỗi tìm kiếm: {str(e)}"
        
        fallback_tool = StructuredTool.from_function(
            func=fallback_search,
            name="search_information",
            description="Tìm kiếm thông tin về một chủ đề",
            coroutine=fallback_search
        )
        
        return [fallback_tool]
        
    def _create_agent(self):
        """
        Tạo agent với tools và prompt template
        """
        # Tạo system prompt cho agent
        tool_descriptions = "\n".join([f"- {tool.name}: {tool.description}" for tool in self.tools])
        
        system_prompt = f"""Bạn là một trợ lý AI chuyên nghiệp trong việc nghiên cứu và tạo timeline cho các sự kiện. 

Nhiệm vụ của bạn:
1. Phân tích yêu cầu của người dùng về chủ đề timeline
2. Sử dụng các tools ưu tiên sử dụng tool get_big_story để tìm kiếm thông tin cần thiết
3. Tổng hợp thông tin thành timeline có cấu trúc và chi tiết

Các tools có sẵn:
{tool_descriptions}

Quy trình làm việc:
1. Phân tích chủ đề cần tạo timeline bằng cách dùng tool get_big_story để tìm kiếm thông tin về chủ đề
2. Sử dụng tools phù hợp để thu thập thông tin, ưu tiên sử dụng tool get_big_story để tìm kiếm thông tin về chủ đề
3. Tổ chức thông tin theo thứ tự thời gian
4. Tạo timeline hoàn chỉnh với các mốc quan trọng

CHỈ DẪN ĐẶC BIỆT VỀ NỘI DUNG:
1. Mỗi mốc sự kiện PHẢI có ít nhất 150 chữ, bao gồm:
   - THÔNG TIN NỀN (30-40 chữ): Bối cảnh trước khi sự kiện xảy ra
   - DIỄN BIẾN CHI TIẾT (60-80 chữ): Mô tả đầy đủ sự kiện, ai làm gì, ở đâu, như thế nào
   - TÁC ĐỘNG & HẬU QUẢ (40-60 chữ): Ảnh hưởng, phản ứng từ các bên liên quan
   - NGUỒN TIN: BẮT BUỘC phải có URL đầy đủ (https://...) nếu trích dẫn từ nguồn cụ thể

2. Phải đào sâu từng mốc riêng biệt, không viết chung chung hoặc sơ sài
3. Bổ sung các chi tiết quan trọng, các con số, và phát ngôn trích dẫn
4. Nếu có ý kiến chữ chuyên gia/nhà phân tích, trích nguyên văn phát biểu, ghi rõ tên, chức danh

QUY ĐỊNH VỀ NGUỒN TIN:
1. TUYỆT ĐỐI KHÔNG tạo nguồn tin giả như "Báo X ngày Y-Z" mà không cung cấp URL
2. Khi trích dẫn báo chí: phải cung cấp URL đầy đủ (https://...)
3. Khi trích dẫn mạng xã hội: phải cung cấp URL đến bài đăng cụ thể
4. Nếu không có URL cụ thể: ghi rõ "Không có nguồn URL cụ thể" thay vì bịa đặt nguồn

CẢNH BÁO VỀ THỜI GIAN:
1. TUYỆT ĐỐI KHÔNG tự thêm năm vào thời gian nếu nguồn không nêu rõ
2. Giữ nguyên định dạng thời gian như trong nguồn (ví dụ: "Ngày 18-5" hoặc "Chiều 18-5")
3. Không đoán năm nếu nguồn không ghi rõ, ngay cả khi bạn nghĩ bạn biết đó là năm nào
"""

        # Tạo prompt template
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=system_prompt),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        # Tạo agent với OpenAI Functions
        agent = initialize_agent(
            tools=self.tools,
            llm=self.llm,
            agent=AgentType.OPENAI_FUNCTIONS,
            prompt=prompt,
            verbose=True,
            max_iterations=10,
            early_stopping_method="generate"
        )
        
        self.agent = agent
        
    async def generate_timeline(self, topic: str, milestone_count: int = 8, timeline_type: str = "chronological") -> str:
        """
        Tạo timeline cho một chủ đề bằng cách để agent tự quyết định
        
        Args:
            topic: Chủ đề cần tạo timeline
            milestone_count: Số mốc thời gian  
            timeline_type: Loại timeline - "chronological" hoặc "storyline"
        """
        if not self.agent:
            await self.setup_agent()
        
        # Tạo query khác nhau tùy theo loại timeline
        if timeline_type == "storyline":
            query = f"""
            Hãy tạo một bài viết phân tích chuyên sâu về chủ đề: "{topic}"
            
            Cấu trúc bài viết:
            1. **Tóm tắt toàn cảnh sự việc**: Đoạn mở đầu tổng quan về sự việc
            2. **Các diễn biến chính**: Chia thành {milestone_count} phần với tiêu đề in đậm, mỗi phần phân tích một khía cạnh/diễn biến quan trọng
            
            Yêu cầu:
            - Mỗi phần có tiêu đề in đậm (sử dụng **Tiêu đề**)
            - Nội dung chi tiết, phân tích sâu từng khía cạnh
            - Không cần ghi rõ thời gian cụ thể, tập trung vào thông tin và phân tích
            - Bao gồm các nguồn tham khảo ở cuối
            
            Hãy sử dụng tool get_big_story để tìm thông tin cần thiết và tạo bài viết hoàn chỉnh.
            """
        else:  # chronological
            query = f"""
            Hãy tạo một timeline chi tiết về chủ đề: "{topic}"
            
            Yêu cầu:
            - Timeline cần có {milestone_count} mốc thời gian quan trọng
            - Mỗi mốc cần có ngày tháng cụ thể (nếu có)
            - Format: **[Thời gian]**: Mô tả sự kiện
            - Mô tả ngắn gọn nhưng đầy đủ về sự kiện
            - Sắp xếp theo thứ tự thời gian
            - Bao gồm các nguồn tham khảo ở cuối
            
            Hãy sử dụng tool get_big_story để tìm thông tin cần thiết và tạo timeline hoàn chỉnh.
            """
        
        try:
            # Chạy agent
            result = await self.agent.arun(query)
            
            # Log kết quả
           
            
            return result
            
        except Exception as e:
            error_msg = f"Lỗi khi tạo timeline với agent: {str(e)}"
            print(error_msg)
            return error_msg
    
    
    async def close(self):
        """
        Đóng kết nối
        """
        if self.mcp_client:
            await self.mcp_client.disconnect() 
            
    async def generate_perspective(self, timeline_content: str, perspective_type: str, topic: str) -> str:
        """
        Tạo góc nhìn dựa trên timeline đã tạo
        
        Args:
            timeline_content: Nội dung timeline đã tạo
            perspective_type: Loại góc nhìn (người dân, chuyên gia, người trong cuộc, etc.)
            topic: Chủ đề của timeline
            
        Returns:
            Góc nhìn được tạo từ LLM
        """
        if not self.llm:
            # Khởi tạo ChatOpenAI nếu chưa có
            self.llm = ChatOpenAI(
                model=self.model_name,
                temperature=0.7,  # Tăng temperature để có sự đa dạng trong góc nhìn
                openai_api_key=OPENAI_API_KEY
            )
        
        # Tạo prompt để yêu cầu LLM tạo góc nhìn
        prompt = f"""
        Bạn là một biên tập viên hoặc nhà báo chuyên nghiệp, có khả năng phân tích và trình bày các góc nhìn đa chiều về các sự kiện một cách khách quan.
        
        Dưới đây là một timeline/bài viết về chủ đề: "{topic}"
        
        {timeline_content}
        
        Hãy viết một đoạn phân tích ngắn (khoảng 200-300 từ) trình bày góc nhìn, phản ứng và đánh giá từ khía cạnh của "{perspective_type}" về sự kiện này.
        
        Lưu ý:
        1. Viết ở ngôi thứ ba, với phong cách của một nhà báo khách quan
        2. KHÔNG sử dụng các đại từ nhân xưng ngôi thứ nhất như "tôi", "chúng tôi"
        3. Sử dụng các cụm từ như "Theo góc nhìn của {perspective_type}", "Từ phía {perspective_type}", "Đại diện {perspective_type} cho rằng"
        4. Thêm các chi tiết cụ thể, phân tích và đánh giá phù hợp với đối tượng
        5. Tạo một góc nhìn khách quan và có căn cứ dựa trên thông tin trong timeline
        6. Có thể thêm một số thông tin hợp lý không có trong timeline để làm phong phú góc nhìn
        
        Đoạn văn nên có format:
        
        "Theo góc nhìn của [perspective_type], sự kiện này..."
        """
        with tracer.start_span("generate_perspective") as span:
            send_log_to_loki(
                f"Đang tạo góc nhìn cho timeline về '{topic}' từ góc nhìn '{perspective_type}'",
                {
                    "topic": topic,
                    "perspective_type": perspective_type,
                    "timeline_content": timeline_content[:100]  # Chỉ gửi 100 ký tự đầu tiên để tránh quá dài
                }
            ) 
        try:
            # Gọi LLM để tạo góc nhìn
            messages = [{"role": "user", "content": prompt}]
            response = await self.llm.ainvoke(messages)
            
            # Trích xuất nội dung
            perspective_content = response.content if hasattr(response, 'content') else str(response)
            
            return perspective_content
            
        except Exception as e:
            error_msg = f"Lỗi khi tạo góc nhìn: {str(e)}"
            print(error_msg)
            return error_msg

    async def generate_timeline_with_focus(self, topic: str, focus_people: List[str], milestone_count: int = 8, timeline_type: str = "chronological") -> str:
        """
        Tạo timeline cho một chủ đề với tập trung vào những người cụ thể sử dụng tool choose_relevant_posts
        
        Args:
            topic: Chủ đề cần tạo timeline
            focus_people: Danh sách người cần tập trung trong timeline
            milestone_count: Số mốc thời gian  
            timeline_type: Loại timeline - "chronological" hoặc "storyline"
        """
        if not self.agent:
            await self.setup_agent()
        
        # Tạo query bao gồm chủ đề và danh sách người
        focus_people_str = ", ".join(focus_people) if focus_people and len(focus_people) > 0 else ""
        search_query = topic
        if focus_people_str:
            search_query = f"{topic} liên quan đến {focus_people_str}"
        
        # Gọi tool choose_relevant_posts để tìm kiếm thông tin
        try:
            print(f"Searching for information about: {search_query}")
            
            # Tạo query để tìm kiếm bài viết liên quan
            query_for_agent = f"""
            Hãy sử dụng các công cụ tìm kiếm để thu thập thông tin về chủ đề: "{topic}"
            
            Đặc biệt tập trung vào vai trò và thông tin liên quan đến: {focus_people_str}
            
            Sau khi thu thập thông tin, hãy tạo một {timeline_type} timeline với {milestone_count} mốc thời gian quan trọng.
            
            Yêu cầu:
            1. Tìm kiếm thông tin chi tiết về {focus_people_str} trong sự kiện "{topic}"
            2. Tổng hợp các dữ kiện quan trọng, đặc biệt chú ý đến hành động và vai trò của {focus_people_str}
            3. Sắp xếp các sự kiện theo trình tự thời gian (nếu là chronological) hoặc theo các khía cạnh quan trọng (nếu là storyline)
            4. Tạo timeline hoàn chỉnh với thông tin chính xác và có tổ chức
            
            Hãy bắt đầu bằng cách tìm kiếm thông tin với các công cụ có sẵn.
            """
            
            # Gọi agent để xử lý yêu cầu
            result = await self.agent.arun(query_for_agent)
            
            return result
            
        except Exception as e:
            error_msg = f"Lỗi khi tạo timeline với focus: {str(e)}"
            print(error_msg)
            return error_msg 

    async def arun(self):
        """
        Chạy agent để tạo timeline
        """
        try:
            # Bước 1: Phân tích chủ đề và tạo danh sách từ khóa tìm kiếm
            print("Đang phân tích chủ đề...")
            search_queries = await self._generate_search_queries()
            
            # Bước 2: Tìm kiếm và thu thập thông tin
            print(f"Đang tìm kiếm thông tin với {len(search_queries)} từ khóa...")
            self.mcp_results = await self._search_and_process(search_queries)
            
            # Bước 3: Tạo timeline từ thông tin thu thập được
            print("Đang tạo timeline...")
            timeline = await self._generate_timeline()
            
            # Bước 4: Xử lý hậu kỳ để loại bỏ các năm giả mạo và đảm bảo có nguồn tham khảo
            print("Đang thực hiện xử lý hậu kỳ...")
            timeline = post_process_timeline(timeline)
            
            return timeline
            
        except Exception as e:
            print(f"Lỗi trong quá trình tạo timeline: {str(e)}")
            return f"Không thể tạo timeline. Lỗi: {str(e)}" 