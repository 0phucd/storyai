import os
import uvicorn
from fastapi import FastAPI, Request, Form, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, Annotated, List
from pydantic import BaseModel
import asyncio
import uuid
from datetime import datetime
import threading
from send_log_loki import send_log_to_loki
from opentelemetry import trace
from send_trace_to_tempo import tracer
# Import MCP Timeline Integration
from mcp_timeline_integration import AgentBasedMCPTimelineIntegration
from prometheus_client import CollectorRegistry, Gauge, Counter, Histogram
from send_metric_mimir import generate_remote_write_payload, send_metric
# Import luồng trực tiếp MCP với LangChain Agent
from direct_mcp_timeline import DirectMCPTimeline

# Import LangChain MCP Agent cho perspective
from langchain_mcp_agent import MCPTimelineAgent

# --- Định nghĩa khóa cho xử lý đồng thời ---
jobs_lock = threading.Lock()

# Dictionary lưu trữ công việc đang xử lý
timeline_jobs = {}

# --- Định nghĩa model cho API request ---
class TimelineRequest(BaseModel):
    user_topic: str
    total_milestones: int = 8
    user_milestones_list: List[str] = []
    timeline_type: str = "chronological"  # "chronological" hoặc "storyline"

# --- Định nghĩa model cho focus people request ---
class FocusTimelineRequest(BaseModel):
    user_topic: str
    focus_people: List[str]
    total_milestones: int = 8
    timeline_type: str = "chronological"  # "chronological" hoặc "line"
    method: str = "mcp"  # "mcp" hoặc "agent" - chọn phương pháp tạo timeline

# --- Định nghĩa model cho API response ---
class TimelineResponse(BaseModel):
    success: bool = True
    result: str = ""
    error: Optional[str] = None
    job_id: Optional[str] = None
    status: str = "completed"

# --- Model cho perspective request ---
class PerspectiveRequest(BaseModel):
    timeline_content: str
    perspective_type: str
    topic: str

# --- Model cho perspective response ---
class PerspectiveResponse(BaseModel):
    success: bool = True
    perspective: str = ""
    error: Optional[str] = None

# --- Add the new model after the existing model definitions ---
# After the FocusTimelineRequest class add:

class UnifiedTimelineRequest(BaseModel):
    user_topic: str
    total_milestones: int = 8
    user_milestones_list: List[str] = []
    focus_people: List[str] = []
    timeline_type: str = "chronological"  # "chronological" or "storyline"
    method: str = "mcp"  # "mcp" or "agent"

# --- Định nghĩa model cho edit timeline request ---
class EditMilestoneRequest(BaseModel):
    topic: str
    milestone_marker: str
    new_content: str

class AddMilestoneRequest(BaseModel):
    topic: str
    time_marker: str
    title: str
    content: str

class EditSectionRequest(BaseModel):
    topic: str
    section: str
    content: str
    edit_type: str = "replace"  # "replace", "append", "prepend"

# --- Định nghĩa model cho enhance milestone request ---
class EnhanceMilestoneRequest(BaseModel):
    topic: str
    time_marker: str
    title: str
    content: str
    enhance_type: str  # "more_details", "add_sources", "fact_check"

class EnhanceMilestoneResponse(BaseModel):
    success: bool = True
    enhanced_content: str = ""
    error: Optional[str] = None

# --- Định nghĩa model cho refresh milestone request ---
class RefreshMilestoneRequest(BaseModel):
    topic: str
    time_marker: str
    title: str
    content: str

class RefreshMilestoneResponse(BaseModel):
    success: bool = True
    refreshed_content: str = ""
    error: Optional[str] = None

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

REGISTRY = CollectorRegistry()
# Metric cho thời gian xử lý request
REQUEST_PROCESSING_TIME = Histogram(
    'timeline_request_processing_seconds',
    'Time spent processing timeline requests',
    ['endpoint', 'method'],
    registry=REGISTRY
)

# Metric cho số lượng request
REQUEST_COUNT = Counter(
    'timeline_request_total',
    'Total number of timeline requests',
    ['endpoint', 'status'],
    registry=REGISTRY
)

# Metric cho số lượng job đang xử lý
ACTIVE_JOBS = Gauge(
    'timeline_active_jobs',
    'Number of currently active timeline jobs',
    registry=REGISTRY
)

# Metric cho tỷ lệ thành công/thất bại
JOB_STATUS = Counter(
    'timeline_job_status_total',
    'Total number of timeline jobs by status',
    ['status'],
    registry=REGISTRY
)

# --- Cấu hình Templates ---
templates_dir = "templates"
if not os.path.exists(templates_dir):
    os.makedirs(templates_dir)
templates = Jinja2Templates(directory=templates_dir)

# --- Hàm xử lý timeline trong background với MCP ---
def send_log_metric(message, data):
    # Dummy implementation, replace with actual logging if needed
    print(f"[LOG METRIC] {message}: {data}")

async def process_mcp_timeline_job(job_id, user_topic, total_milestones, user_milestones_list, timeline_type="chronological"):
    send_log_metric("Bắt đầu process_mcp_timeline_job", {"job_id": job_id, "topic": user_topic, "step": "start"})
    try:
        print(f"Sử dụng MCP để tạo timeline cho '{user_topic}' - Dạng: {timeline_type}")
        send_log_metric("Khởi tạo AgentBasedMCPTimelineIntegration", {"job_id": job_id, "step": "init_integration"})
        mcp_integration = AgentBasedMCPTimelineIntegration()
        try:
            send_log_metric("Gọi generate_timeline", {"job_id": job_id, "step": "call_generate_timeline"})
            result = await mcp_integration.generate_timeline(
                user_topic=user_topic,
                total_milestones=total_milestones,
                user_milestones_list=user_milestones_list,
                timeline_type=timeline_type
            )
            send_log_metric("Nhận kết quả generate_timeline", {"job_id": job_id, "step": "got_result"})
        except Exception as e:
            import traceback
            traceback.print_exc()
            result = f"Lỗi khi tạo timeline với MCP: {str(e)}"
            send_log_metric("Lỗi generate_timeline", {"job_id": job_id, "step": "error", "error": str(e)})
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "failed",
                    "result": None,
                    "error": result,
                    "timestamp": datetime.now().isoformat()
                }
            return
        finally:
            await mcp_integration.close()
            send_log_metric("Đóng MCP integration", {"job_id": job_id, "step": "close_integration"})
        with jobs_lock:
            timeline_jobs[job_id] = {
                "status": "completed",
                "result": result, 
                "error": None,
                "timestamp": datetime.now().isoformat()
            }
        send_metric()
    except Exception as e:
        import traceback
        traceback.print_exc()
        send_log_metric("Lỗi tổng MCP", {"job_id": job_id, "step": "error", "error": str(e)})
        with jobs_lock:
            timeline_jobs[job_id] = {
                "status": "failed",
                "result": None,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }

# --- Hàm xử lý timeline với LangChain Agent ---
async def process_agent_timeline_job(job_id, user_topic, total_milestones, timeline_type="chronological"):
    """
    Hàm xử lý timeline với LangChain Agent
    """
    try:
        print(f"Sử dụng LangChain Agent để tạo timeline cho '{user_topic}' - Dạng: {timeline_type}")
        
        # Tạo instance của DirectMCPTimeline (LangChain Agent)
        direct_mcp = DirectMCPTimeline()
        
        try:
            # Gọi phương thức generate_timeline
            result = await direct_mcp.generate_timeline(
                topic=user_topic,
                milestone_count=total_milestones,
                timeline_type=timeline_type
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            result = f"Lỗi khi tạo timeline với LangChain Agent: {str(e)}"
            # Cập nhật kết quả lỗi vào timeline_jobs
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "failed",
                    "result": None,
                    "error": result,
                    "timestamp": datetime.now().isoformat()
                }
            return
        finally:
            # Đóng kết nối
            await direct_mcp.close()
        
        # Cập nhật kết quả vào timeline_jobs
        with jobs_lock:
            timeline_jobs[job_id] = {
                "status": "completed",
                "result": result, 
                "error": None,
                "timestamp": datetime.now().isoformat()
            }
            send_metric()
    except Exception as e:
        # Nếu có lỗi, cập nhật lỗi vào timeline_jobs
        import traceback
        traceback.print_exc()
        with jobs_lock:
            timeline_jobs[job_id] = {
                "status": "failed",
                "result": None,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }

# --- API endpoint cho MCP timeline (async) ---
@app.post("/api/timeline/mcp", response_model=TimelineResponse)
async def timeline_mcp_api(background_tasks: BackgroundTasks, request_data: TimelineRequest):
    """
    API endpoint cho việc tạo timeline sử dụng MCP (async)
    
    Request body example:
    {
        "user_topic": "Vụ bê bối kẹo KERA",
        "total_milestones": 8,
        "user_milestones_list": ["Kẹo KERA bị phát hiện có chất gây ảo giác", "Cơ quan chức năng vào cuộc"]
    }
    """
    try:
        # Kiểm tra thông tin đầu vào
        if not request_data.user_topic:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Vui lòng nhập chủ đề sự kiện", "result": ""}
            )
        
        # Kiểm tra số mốc
        if len(request_data.user_milestones_list) > request_data.total_milestones:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": f"Số mốc thời gian phải lớn hơn hoặc bằng số mốc gợi ý", "result": ""}
            )
        
        # Tạo job_id
        job_id = str(uuid.uuid4())
        
        # Đăng ký job với status "processing"
        with jobs_lock:
            timeline_jobs[job_id] = {
                "status": "processing",
                "result": None,
                "error": None,
                "timestamp": datetime.now().isoformat()
            }
        
        # Thêm task vào background
        background_tasks.add_task(
            process_mcp_timeline_job, 
                job_id,
                request_data.user_topic, 
                request_data.total_milestones, 
            request_data.user_milestones_list,
            request_data.timeline_type
        )
        
        return TimelineResponse(
            success=True, 
            result="", 
            job_id=job_id, 
            status="processing"
        )
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e), "result": ""}
        )

# --- API endpoint cho LangChain Agent timeline (async) ---
@app.post("/api/timeline/agent", response_model=TimelineResponse)
async def timeline_agent_api(background_tasks: BackgroundTasks, request_data: TimelineRequest):
    """
    API endpoint cho việc tạo timeline sử dụng LangChain Agent (async)
    """
    with tracer.start_as_current_span("process_timeline_job") as span:
        send_log_to_loki(
            "Bắt đầu xử lý timeline với LangChain Agent",
            {
                "user_topic": request_data.user_topic,
                "total_milestones": request_data.total_milestones,
                "timeline_type": request_data.timeline_type
            }
        )
        try:
            # Kiểm tra thông tin đầu vào
            if not request_data.user_topic:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Vui lòng nhập chủ đề sự kiện", "result": ""}
                )
            
            # Tạo job_id
            job_id = str(uuid.uuid4())
            
            # Đăng ký job với status "processing"
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "processing",
                    "result": None,
                    "error": None,
                    "timestamp": datetime.now().isoformat()
                }
            
            # Thêm task vào background
            background_tasks.add_task(
                process_agent_timeline_job, 
                    job_id,
                request_data.user_topic, 
                request_data.total_milestones,
                request_data.timeline_type
            )
            send_metric() 
            return TimelineResponse(
                success=True,
                result="",
                job_id=job_id,
                status="processing"
            )
        except Exception as e:
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": str(e), "result": ""}
            )

# --- API endpoint cho MCP timeline (sync) ---
@app.post("/api/timeline/mcp/sync", response_model=TimelineResponse)
async def timeline_mcp_sync_api(request_data: TimelineRequest):
    """
    API endpoint cho việc tạo timeline sử dụng MCP (đồng bộ)
    """
    try:
        # Kiểm tra thông tin đầu vào
        if not request_data.user_topic:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Vui lòng nhập chủ đề sự kiện", "result": ""}
            )
        
        print(f"Sử dụng MCP để tạo timeline cho '{request_data.user_topic}' (sync)")
        
        # Tạo instance của MCPTimelineIntegration
        mcp_integration = AgentBasedMCPTimelineIntegration()
        
        # Gọi phương thức generate_timeline
        result = await mcp_integration.generate_timeline(
            user_topic=request_data.user_topic,
            total_milestones=request_data.total_milestones,
            user_milestones_list=request_data.user_milestones_list,
            timeline_type=request_data.timeline_type
        )
        send_metric() 
        return TimelineResponse(
            success=True,
            result=result,
            status="completed"
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e), "result": "", "status": "failed"}
        )

# --- API endpoint cho LangChain Agent timeline (sync) ---
@app.post("/api/timeline/agent/sync", response_model=TimelineResponse)
async def timeline_agent_sync_api(request_data: TimelineRequest):
    """
    API endpoint cho việc tạo timeline sử dụng LangChain Agent (đồng bộ)
    """
    try:
        # Kiểm tra thông tin đầu vào
        if not request_data.user_topic:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Vui lòng nhập chủ đề sự kiện", "result": ""}
            )
        
        print(f"Sử dụng LangChain Agent để tạo timeline cho '{request_data.user_topic}' (sync)")
        send_log_to_loki(
            "Bắt đầu tạo timeline với LangChain Agent",
            {
                "user_topic": request_data.user_topic,
            }
        )
        # Tạo instance của DirectMCPTimeline (LangChain Agent)
        direct_mcp = DirectMCPTimeline()
        
        try:
            # Gọi phương thức generate_timeline
            result = await direct_mcp.generate_timeline(
                topic=request_data.user_topic,
                milestone_count=request_data.total_milestones,
                timeline_type=request_data.timeline_type
            )
            send_metric() 
            return TimelineResponse(
                success=True,
                result=result,
                status="completed"
            )
        finally:
            # Đóng kết nối
            await direct_mcp.close()
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e), "result": "", "status": "failed"}
        )

# --- API endpoint để kiểm tra status job ---
@app.get("/api/timeline/{job_id}", response_model=TimelineResponse)
async def get_timeline_status(job_id: str):
    """
    Kiểm tra trạng thái của job timeline
    """
    with jobs_lock:
        if job_id not in timeline_jobs:
            return JSONResponse(
                status_code=404,
                content={"success": False, "error": "Job không tồn tại", "result": "", "status": "not_found"}
            )
        
        job_data = timeline_jobs[job_id]
        return TimelineResponse(
            success=job_data["status"] == "completed",
            result=job_data["result"] or "",
            error=job_data["error"],
            job_id=job_id,
            status=job_data["status"]
        )

# --- Web Interface ---
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """
    Trang chủ với form tạo timeline
    """
    return templates.TemplateResponse("index_mcp.html", {
        "request": request,
        "user_topic": "",
        "result": "",
        "error": "",
        "milestones": [],
        "focus_people": []
    })

@app.post("/", response_class=HTMLResponse)
async def create_timeline(
    request: Request,
    user_topic: Annotated[str, Form()],
    user_milestones: Annotated[List[str], Form()] = [],
    focus_people: Annotated[List[str], Form()] = [],
    num_milestones: Annotated[Optional[int], Form()] = None,
    method: Annotated[str, Form()] = "mcp",  # "mcp" hoặc "agent"
    timeline_type: Annotated[str, Form()] = "chronological"  # "chronological" hoặc "storyline"
):
    """
    Xử lý form tạo timeline
    """
    try:
        # Xử lý đầu vào
        if not user_topic:
            return templates.TemplateResponse("index_mcp.html", {
                "request": request,
                "user_topic": user_topic,
                "result": "",
                "error": "Vui lòng nhập chủ đề sự kiện",
                "milestones": user_milestones,
                "focus_people": focus_people
            })
        
        total_milestones = num_milestones or 8
        
        # Lọc bỏ các mốc rỗng
        filtered_milestones = [m.strip() for m in user_milestones if m.strip()]
        
        # Lọc bỏ các người tập trung rỗng
        filtered_focus_people = [p.strip() for p in focus_people if p.strip()]
        
        # Debug info
        print(f"=== DEBUG TIMELINE GENERATION ===")
        print(f"Chủ đề: {user_topic}")
        print(f"Dạng timeline: {timeline_type}")
        print(f"Phương pháp: {method}")
        print(f"Số mốc: {total_milestones}")
        print(f"Mốc gợi ý: {filtered_milestones}")
        print(f"Người tập trung: {filtered_focus_people}")
        print(f"=====================================")
        
        if method == "agent":
            # Sử dụng LangChain Agent
            direct_mcp = DirectMCPTimeline()
            try:
                # Nếu có người tập trung, sử dụng phương thức generate_timeline_with_focus
                if filtered_focus_people:
                    result = await direct_mcp.generate_timeline_with_focus(
                        topic=user_topic,
                        focus_people=filtered_focus_people,
                        milestone_count=total_milestones,
                        timeline_type=timeline_type
                    )
                else:
                    result = await direct_mcp.generate_timeline(
                        topic=user_topic,
                        milestone_count=total_milestones,
                        timeline_type=timeline_type
                    )
            finally:
                await direct_mcp.close()
        else:
            # Sử dụng MCP trực tiếp (mặc định)
            if filtered_focus_people:
                # Sử dụng MCPTimelineAgent nếu có người tập trung
                agent = MCPTimelineAgent()
                try:
                    result = await agent.generate_timeline_with_focus(
                        topic=user_topic,
                        focus_people=filtered_focus_people,
                        milestone_count=total_milestones,
                        timeline_type=timeline_type
                    )
                finally:
                    await agent.close()
            else:
                # Sử dụng phương thức cũ nếu không có người tập trung
                mcp_integration = AgentBasedMCPTimelineIntegration()
                try:
                    result = await mcp_integration.generate_timeline(
                        user_topic=user_topic,
                        total_milestones=total_milestones,
                        user_milestones_list=filtered_milestones,
                        timeline_type=timeline_type
                    )
                finally:
                    await mcp_integration.close()
        
        return templates.TemplateResponse("index_mcp.html", {
            "request": request,
            "user_topic": user_topic,
            "result": result,
            "error": "",
            "milestones": filtered_milestones,
            "focus_people": filtered_focus_people
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        
        return templates.TemplateResponse("index_mcp.html", {
            "request": request,
            "user_topic": user_topic,
            "result": "",
            "error": f"Lỗi khi tạo timeline 574: {str(e)}",
            "milestones": user_milestones,
            "focus_people": focus_people
        })

# --- API endpoint cho việc tạo góc nhìn từ timeline (API version) ---
@app.post("/api/perspective", response_model=PerspectiveResponse)
async def api_generate_perspective(request_data: PerspectiveRequest):
    """
    API endpoint cho việc tạo góc nhìn từ timeline (dành cho Postman/API clients)
    
    Request body example:
    {
        "timeline_content": "Timeline content...",
        "perspective_type": "Người dân thường",
        "topic": "Vụ bê bối kẹo KERA"
    }
    """
    with tracer.start_as_current_span("api_generate_perspective") as span:
        send_log_to_loki(
            "Bắt đầu tạo góc nhìn qua API",
            {
                "perspective_type": request_data.perspective_type,
                "topic": request_data.topic,
                "timeline_content_length": len(request_data.timeline_content)
            }
        )
        try:
            # Kiểm tra thông tin đầu vào
            if not request_data.timeline_content:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Nội dung timeline không được để trống", "perspective": ""}
                )
                
            if not request_data.perspective_type:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Loại góc nhìn không được để trống", "perspective": ""}
                )
                
            # Tạo instance MCPTimelineAgent để sử dụng
            agent = MCPTimelineAgent(model_name="gpt-4o")
            
            try:
                # Gọi phương thức tạo góc nhìn
                perspective_content = await agent.generate_perspective(
                    timeline_content=request_data.timeline_content,
                    perspective_type=request_data.perspective_type,
                    topic=request_data.topic
                )
                
                send_log_to_loki(
                    "Hoàn thành tạo góc nhìn qua API",
                    {
                        "perspective_type": request_data.perspective_type,
                        "topic": request_data.topic,
                        "perspective_content_length": len(perspective_content)
                    }
                )
                
                return PerspectiveResponse(
                    success=True,
                    perspective=perspective_content
                )
                
            finally:
                # Đóng kết nối nếu cần
                await agent.close()
                
        except Exception as e:
            import traceback
            traceback.print_exc()
            send_log_to_loki(
                "Lỗi khi tạo góc nhìn qua API",
                {
                    "error": str(e),
                    "perspective_type": request_data.perspective_type,
                    "topic": request_data.topic
                }
            )
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": str(e), "perspective": ""}
            )

# --- API endpoint cho timeline với focus people (unified) ---
@app.post("/api/timeline/focus", response_model=TimelineResponse)
async def timeline_focus_api(background_tasks: BackgroundTasks, request_data: FocusTimelineRequest):
    """
    API endpoint cho việc tạo timeline với tập trung vào người cụ thể
    Có thể chọn phương pháp thông qua trường "method"
    
    Request body example:
    {
        "user_topic": "Vụ bê bối kẹo KERA",
        "focus_people": ["Nguyễn Văn A", "CEO Công ty X"],
        "total_milestones": 8,
        "timeline_type": "chronological",
        "method": "mcp"
    }
    
    method có thể là:
    - "mcp": Sử dụng MCP Trực tiếp (tương đương button "MCP Trực tiếp")
    - "agent": Sử dụng LangChain Agent (tương đương button "LangChain Agent")
    """
    with tracer.start_as_current_span("process_focus_timeline_job") as span:
        send_log_to_loki(
            "Bắt đầu xử lý timeline với focus people",
            {
                "user_topic": request_data.user_topic,
                "focus_people": request_data.focus_people,
                "total_milestones": request_data.total_milestones,
                "timeline_type": request_data.timeline_type,
                "method": request_data.method
            }
        )
        try:
            # Kiểm tra thông tin đầu vào
            if not request_data.user_topic:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Vui lòng nhập chủ đề sự kiện", "result": ""}
                )
            
            if not request_data.focus_people or len(request_data.focus_people) == 0:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Vui lòng nhập ít nhất một người để tập trung", "result": ""}
                )
            
            # Kiểm tra method hợp lệ
            if request_data.method not in ["mcp", "agent"]:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Method phải là 'mcp' hoặc 'agent'", "result": ""}
                )
            
            # Tạo job_id
            job_id = str(uuid.uuid4())
            
            # Đăng ký job với status "processing"
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "processing",
                    "result": None,
                    "error": None,
                    "timestamp": datetime.now().isoformat(),
                    "method": request_data.method
                }
            
            # Chọn background task dựa trên method
            if request_data.method == "agent":
                # Sử dụng LangChain Agent
                background_tasks.add_task(
                    process_agent_focus_timeline_job, 
                    job_id,
                    request_data.user_topic, 
                    request_data.focus_people,
                    request_data.total_milestones,
                    request_data.timeline_type
                )
            else:
                # Sử dụng MCP Trực tiếp (mặc định)
                background_tasks.add_task(
                    process_mcp_focus_timeline_job, 
                    job_id,
                    request_data.user_topic, 
                    request_data.focus_people,
                    request_data.total_milestones,
                    request_data.timeline_type
                )
            
            return TimelineResponse(
                success=True,
                result="",
                job_id=job_id,
                status="processing"
            )
        
        except Exception as e:
            send_log_to_loki(
                "Lỗi khi xử lý timeline với focus people",
                {
                    "user_topic": request_data.user_topic,
                    "focus_people": request_data.focus_people,
                    "method": request_data.method,
                    "error": str(e)
                }
            )
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": str(e), "result": ""}
            )

# --- API endpoint cho timeline với focus people (sync) ---
@app.post("/api/timeline/focus/sync", response_model=TimelineResponse)
async def timeline_focus_sync_api(request_data: FocusTimelineRequest):
    """
    API endpoint cho việc tạo timeline với tập trung vào người cụ thể (đồng bộ)
    
    Request body example:
    {
        "user_topic": "Vụ bê bối kẹo KERA",
        "focus_people": ["Nguyễn Văn A", "CEO Công ty X"],
        "total_milestones": 8,
        "timeline_type": "chronological"
    }
    """
    with tracer.start_as_current_span("process_focus_timeline_sync") as span:
        send_log_to_loki(
            "Bắt đầu xử lý timeline đồng bộ với focus people",
            {
                "user_topic": request_data.user_topic,
                "focus_people": request_data.focus_people,
                "total_milestones": request_data.total_milestones,
                "timeline_type": request_data.timeline_type
            }
        )
        try:
            # Kiểm tra thông tin đầu vào
            if not request_data.user_topic:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Vui lòng nhập chủ đề sự kiện", "result": ""}
                )
            
            if not request_data.focus_people or len(request_data.focus_people) == 0:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Vui lòng nhập ít nhất một người để tập trung", "result": ""}
                )
            
            # Tạo instance của MCPTimelineAgent để sử dụng
            agent = MCPTimelineAgent()
            
            try:
                # Gọi phương thức generate_timeline_with_focus
                result = await agent.generate_timeline_with_focus(
                    topic=request_data.user_topic,
                    focus_people=request_data.focus_people,
                    milestone_count=request_data.total_milestones,
                    timeline_type=request_data.timeline_type
                )
                
                send_log_to_loki(
                    "Hoàn thành timeline đồng bộ với focus people",
                    {
                        "user_topic": request_data.user_topic,
                        "focus_people": request_data.focus_people,
                        "total_milestones": request_data.total_milestones
                    }
                )
                
                return TimelineResponse(
                    success=True,
                    result=result,
                    status="completed"
                )
                
            finally:
                # Đóng kết nối
                await agent.close()
                
        except Exception as e:
            send_log_to_loki(
                "Lỗi khi xử lý timeline đồng bộ với focus people",
                {
                    "user_topic": request_data.user_topic,
                    "focus_people": request_data.focus_people,
                    "error": str(e)
                }
            )
            import traceback
            traceback.print_exc()
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": str(e), "result": "", "status": "failed"}
            )

# --- Function xử lý background task cho focus timeline ---
async def process_focus_timeline_job(job_id, user_topic, focus_people, total_milestones, timeline_type="chronological"):
    """
    Hàm xử lý timeline với focus people trong background
    """
    with tracer.start_as_current_span("process_focus_timeline_job_bg") as span:
        send_log_to_loki(
            f"Bắt đầu xử lý background job cho timeline về '{user_topic}' với focus people",
            {
                "job_id": job_id,
                "user_topic": user_topic,
                "focus_people": focus_people,
                "total_milestones": total_milestones,
                "timeline_type": timeline_type
            }
        )
        try:
            print(f"Sử dụng MCPTimelineAgent để tạo timeline cho '{user_topic}' với focus people: {focus_people}")
            
            # Tạo instance của MCPTimelineAgent
            agent = MCPTimelineAgent()
            
            try:
                # Gọi phương thức generate_timeline_with_focus
                result = await agent.generate_timeline_with_focus(
                    topic=user_topic,
                    focus_people=focus_people,
                    milestone_count=total_milestones,
                    timeline_type=timeline_type
                )
            except Exception as e:
                import traceback
                traceback.print_exc()
                result = f"Lỗi khi tạo timeline với focus people: {str(e)}"
                send_log_to_loki(
                    "Lỗi khi tạo timeline với focus people",
                    {
                        "job_id": job_id,
                        "user_topic": user_topic,
                        "focus_people": focus_people,
                        "error": str(e)
                    }
                )
                with jobs_lock:
                    timeline_jobs[job_id] = {
                        "status": "failed",
                        "result": None,
                        "error": result,
                        "timestamp": datetime.now().isoformat()
                    }
                return
            finally:
                await agent.close()
                
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "completed",
                    "result": result, 
                    "error": None,
                    "timestamp": datetime.now().isoformat()
                }
                
            send_log_to_loki(
                "Hoàn thành background job cho timeline với focus people",
                {
                    "job_id": job_id,
                    "user_topic": user_topic,
                    "focus_people": focus_people
                }
            )
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "failed",
                    "result": None,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                }

# --- API endpoint cho việc tạo góc nhìn từ timeline (UI version) ---
@app.post("/generate_perspective", response_model=PerspectiveResponse)
async def generate_perspective(request_data: PerspectiveRequest):
    """
    API endpoint cho việc tạo góc nhìn từ timeline đã có (used by UI)
    
    Request body example:
    {
        "timeline_content": "Timeline content...",
        "perspective_type": "Người dân thường",
        "topic": "Vụ bê bối kẹo KERA"
    }
    """
    with tracer.start_as_current_span("generate_perspective") as span:
        send_log_to_loki(
            "Bắt đầu tạo góc nhìn cho timeline (UI)",
            {
                "perspective_type": request_data.perspective_type,
                "topic": request_data.topic,
                "timeline_content_length": len(request_data.timeline_content)
            }
        )
        try:
            # Kiểm tra thông tin đầu vào
            if not request_data.timeline_content:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Nội dung timeline không được để trống", "perspective": ""}
                )
                
            if not request_data.perspective_type:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Loại góc nhìn không được để trống", "perspective": ""}
                )
                
            # Tạo instance MCPTimelineAgent để sử dụng
            agent = MCPTimelineAgent(model_name="gpt-4o")
            
            try:
                # Gọi phương thức tạo góc nhìn
                perspective_content = await agent.generate_perspective(
                    timeline_content=request_data.timeline_content,
                    perspective_type=request_data.perspective_type,
                    topic=request_data.topic
                )
                
                send_log_to_loki(
                    "Hoàn thành tạo góc nhìn cho timeline (UI)",
                    {
                        "perspective_type": request_data.perspective_type,
                        "topic": request_data.topic,
                        "perspective_content_length": len(perspective_content)
                    }
                )
                
                return PerspectiveResponse(
                    success=True,
                    perspective=perspective_content
                )
                
            finally:
                # Đóng kết nối nếu cần
                await agent.close()
                
        except Exception as e:
            import traceback
            traceback.print_exc()
            send_log_to_loki(
                "Lỗi khi tạo góc nhìn (UI)",
                {
                    "error": str(e),
                    "perspective_type": request_data.perspective_type,
                    "topic": request_data.topic
                }
            )
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": str(e), "perspective": ""}
            )

# --- API endpoint cho MCP Trực tiếp với focus people (async) ---
@app.post("/api/timeline/mcp/focus", response_model=TimelineResponse)
async def timeline_mcp_focus_api(background_tasks: BackgroundTasks, request_data: FocusTimelineRequest):
    """
    API endpoint cho việc tạo timeline sử dụng MCP Trực tiếp với focus people (async)
    
    Request body example:
    {
        "user_topic": "Vụ bê bối kẹo KERA",
        "focus_people": ["Nguyễn Văn A", "CEO Công ty X"],
        "total_milestones": 8,
        "timeline_type": "chronological"
    }
    """
    with tracer.start_as_current_span("timeline_mcp_focus") as span:
        send_log_to_loki(
            "Bắt đầu xử lý timeline MCP với focus people",
            {
                "method": "mcp_direct",
                "user_topic": request_data.user_topic,
                "focus_people": request_data.focus_people,
                "total_milestones": request_data.total_milestones,
                "timeline_type": request_data.timeline_type
            }
        )
        try:
            # Kiểm tra thông tin đầu vào
            if not request_data.user_topic:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Vui lòng nhập chủ đề sự kiện", "result": ""}
                )
            
            if not request_data.focus_people or len(request_data.focus_people) == 0:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Vui lòng nhập ít nhất một người để tập trung", "result": ""}
                )
            
            # Tạo job_id
            job_id = str(uuid.uuid4())
            
            # Đăng ký job với status "processing"
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "processing",
                    "result": None,
                    "error": None,
                    "timestamp": datetime.now().isoformat(),
                    "method": "mcp_direct"
                }
            
            # Thêm task vào background - sử dụng MCP Agent
            background_tasks.add_task(
                process_mcp_focus_timeline_job, 
                job_id,
                request_data.user_topic, 
                request_data.focus_people,
                request_data.total_milestones,
                request_data.timeline_type
            )
            
            return TimelineResponse(
                success=True,
                result="",
                job_id=job_id,
                status="processing"
            )
        
        except Exception as e:
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": str(e), "result": ""}
            )

# --- API endpoint cho LangChain Agent với focus people (async) ---
@app.post("/api/timeline/agent/focus", response_model=TimelineResponse)
async def timeline_agent_focus_api(background_tasks: BackgroundTasks, request_data: FocusTimelineRequest):
    """
    API endpoint cho việc tạo timeline sử dụng LangChain Agent với focus people (async)
    
    Request body example:
    {
        "user_topic": "Vụ bê bối kẹo KERA",
        "focus_people": ["Nguyễn Văn A", "CEO Công ty X"],
        "total_milestones": 8,
        "timeline_type": "chronological"
    }
    """
    with tracer.start_as_current_span("timeline_agent_focus") as span:
        send_log_to_loki(
            "Bắt đầu xử lý timeline LangChain Agent với focus people",
            {
                "method": "langchain_agent",
                "user_topic": request_data.user_topic,
                "focus_people": request_data.focus_people,
                "total_milestones": request_data.total_milestones,
                "timeline_type": request_data.timeline_type
            }
        )
        try:
            # Kiểm tra thông tin đầu vào
            if not request_data.user_topic:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Vui lòng nhập chủ đề sự kiện", "result": ""}
                )
            
            if not request_data.focus_people or len(request_data.focus_people) == 0:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Vui lòng nhập ít nhất một người để tập trung", "result": ""}
                )
            
            # Tạo job_id
            job_id = str(uuid.uuid4())
            
            # Đăng ký job với status "processing"
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "processing",
                    "result": None,
                    "error": None,
                    "timestamp": datetime.now().isoformat(),
                    "method": "langchain_agent"
                }
            
            # Thêm task vào background - sử dụng DirectMCPTimeline
            background_tasks.add_task(
                process_agent_focus_timeline_job, 
                job_id,
                request_data.user_topic, 
                request_data.focus_people,
                request_data.total_milestones,
                request_data.timeline_type
            )
            
            return TimelineResponse(
                success=True,
                result="",
                job_id=job_id,
                status="processing"
            )
        
        except Exception as e:
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": str(e), "result": ""}
            )

# --- Function xử lý background task cho MCP focus timeline ---
async def process_mcp_focus_timeline_job(job_id, user_topic, focus_people, total_milestones, timeline_type="chronological"):
    """
    Hàm xử lý timeline với MCP và focus people trong background
    """
    with tracer.start_as_current_span("process_mcp_focus_timeline_job") as span:
        try:
            print(f"Sử dụng MCPTimelineAgent để tạo timeline cho '{user_topic}' với focus people: {focus_people}")
            
            # Tạo instance của MCPTimelineAgent (MCP Direct)
            agent = MCPTimelineAgent()
            
            try:
                # Gọi phương thức generate_timeline_with_focus
                result = await agent.generate_timeline_with_focus(
                    topic=user_topic,
                    focus_people=focus_people,
                    milestone_count=total_milestones,
                    timeline_type=timeline_type
                )
            except Exception as e:
                import traceback
                traceback.print_exc()
                result = f"Lỗi khi tạo timeline với MCP và focus people: {str(e)}"
                with jobs_lock:
                    timeline_jobs[job_id] = {
                        "status": "failed",
                        "result": None,
                        "error": result,
                        "timestamp": datetime.now().isoformat(),
                        "method": "mcp_direct"
                    }
                return
            finally:
                await agent.close()
                
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "completed",
                    "result": result, 
                    "error": None,
                    "timestamp": datetime.now().isoformat(),
                    "method": "mcp_direct"
                }
                
        except Exception as e:
            import traceback
            traceback.print_exc()
            send_log_to_loki(
                "Lỗi tổng thể khi xử lý timeline với focus people",
                {
                    "job_id": job_id,
                    "user_topic": user_topic,
                    "focus_people": focus_people,
                    "error": str(e)
                }
            )
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "failed",
                    "result": None,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat(),
                    "method": "mcp_direct"
                }

# --- Function xử lý background task cho Agent focus timeline ---
async def process_agent_focus_timeline_job(job_id, user_topic, focus_people, total_milestones, timeline_type="chronological"):
    """
    Hàm xử lý timeline với LangChain Agent và focus people trong background
    """
    with tracer.start_as_current_span("process_agent_focus_timeline_job") as span:
        try:
            print(f"Sử dụng DirectMCPTimeline để tạo timeline cho '{user_topic}' với focus people: {focus_people}")
            
            # Tạo instance của DirectMCPTimeline (LangChain Agent)
            direct_mcp = DirectMCPTimeline()
            
            try:
                # Gọi phương thức generate_timeline_with_focus
                result = await direct_mcp.generate_timeline_with_focus(
                    topic=user_topic,
                    focus_people=focus_people,
                    milestone_count=total_milestones,
                    timeline_type=timeline_type
                )
            except Exception as e:
                import traceback
                traceback.print_exc()
                result = f"Lỗi khi tạo timeline với LangChain Agent và focus people: {str(e)}"
                with jobs_lock:
                    timeline_jobs[job_id] = {
                        "status": "failed",
                        "result": None,
                        "error": result,
                        "timestamp": datetime.now().isoformat(),
                        "method": "langchain_agent"
                    }
                return
            finally:
                await direct_mcp.close()
                
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "completed",
                    "result": result, 
                    "error": None,
                    "timestamp": datetime.now().isoformat(),
                    "method": "langchain_agent"
                }
                
        except Exception as e:
            import traceback
            traceback.print_exc()
            with jobs_lock:
                timeline_jobs[job_id] = {
                    "status": "failed",
                    "result": None,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat(),
                    "method": "langchain_agent"
                }

# --- Add the new unified API endpoint after existing endpoints ---
# Add this new endpoint before the main function:

@app.post("/api/timeline", response_model=TimelineResponse)
async def unified_timeline_api(request_data: UnifiedTimelineRequest):
    """
    Unified API endpoint for timeline generation that handles all cases with optional parameters
    
    Request body example:
    {
        "user_topic": "Vụ bê bối kẹo KERA",
        "total_milestones": 8,
        "user_milestones_list": [],  # Optional
        "focus_people": [],          # Optional
        "timeline_type": "chronological",
        "method": "mcp"
    }
    
    Parameters:
    - user_topic: Required topic for the timeline
    - total_milestones: Number of milestones (default: 8)
    - user_milestones_list: Optional list of user-defined milestones
    - focus_people: Optional list of people to focus on
    - timeline_type: "chronological" or "storyline" (default: "chronological")
    - method: "mcp" or "agent" (default: "mcp")
    """
    with tracer.start_as_current_span("unified_timeline_api") as span:
        send_log_to_loki(
            "Bắt đầu xử lý timeline với API thống nhất",
            {
                "user_topic": request_data.user_topic,
                "total_milestones": request_data.total_milestones,
                "timeline_type": request_data.timeline_type,
                "method": request_data.method,
                "has_focus_people": len(request_data.focus_people) > 0,
                "has_milestones": len(request_data.user_milestones_list) > 0
            }
        )
        try:
            # Kiểm tra thông tin đầu vào
            if not request_data.user_topic:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Vui lòng nhập chủ đề sự kiện", "result": ""}
                )
            
            # Kiểm tra method hợp lệ
            if request_data.method not in ["mcp", "agent"]:
                return JSONResponse(
                    status_code=400,
                    content={"success": False, "error": "Method phải là 'mcp' hoặc 'agent'", "result": ""}
                )
            
            # Lọc danh sách focus_people và milestones
            filtered_focus_people = [p.strip() for p in request_data.focus_people if p.strip()]
            filtered_milestones = [m.strip() for m in request_data.user_milestones_list if m.strip()]
            
            # Quyết định sử dụng phương pháp nào dựa trên tham số
            has_focus_people = len(filtered_focus_people) > 0
            
            if request_data.method == "agent":
                # Sử dụng LangChain Agent
                direct_mcp = DirectMCPTimeline()
                try:
                    if has_focus_people:
                        # Nếu có focus_people, sử dụng generate_timeline_with_focus
                        result = await direct_mcp.generate_timeline_with_focus(
                            topic=request_data.user_topic,
                            focus_people=filtered_focus_people,
                            milestone_count=request_data.total_milestones,
                            timeline_type=request_data.timeline_type
                        )
                    else:
                        # Nếu không có focus_people, sử dụng generate_timeline thông thường
                        result = await direct_mcp.generate_timeline(
                            topic=request_data.user_topic,
                            milestone_count=request_data.total_milestones,
                            timeline_type=request_data.timeline_type
                        )
                finally:
                    await direct_mcp.close()
            else:
                # Sử dụng MCP trực tiếp
                if has_focus_people:
                    # Sử dụng MCPTimelineAgent nếu có focus_people
                    agent = MCPTimelineAgent()
                    try:
                        result = await agent.generate_timeline_with_focus(
                            topic=request_data.user_topic,
                            focus_people=filtered_focus_people,
                            milestone_count=request_data.total_milestones,
                            timeline_type=request_data.timeline_type
                        )
                    finally:
                        await agent.close()
                else:
                    # Sử dụng AgentBasedMCPTimelineIntegration nếu không có focus_people
                    mcp_integration = AgentBasedMCPTimelineIntegration()
                    try:
                        result = await mcp_integration.generate_timeline(
                            user_topic=request_data.user_topic,
                            total_milestones=request_data.total_milestones,
                            user_milestones_list=filtered_milestones,
                            timeline_type=request_data.timeline_type
                        )
                    finally:
                        await mcp_integration.close()
            
            send_log_to_loki(
                "Hoàn thành xử lý timeline với API thống nhất",
                {
                    "user_topic": request_data.user_topic,
                    "method": request_data.method,
                    "has_focus_people": has_focus_people
                }
            )
            
            send_metric()
            
            return TimelineResponse(
                success=True,
                result=result,
                status="completed"
            )
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            send_log_to_loki(
                "Lỗi khi xử lý timeline với API thống nhất",
                {
                    "user_topic": request_data.user_topic,
                    "method": request_data.method,
                    "error": str(e)
                }
            )
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": str(e), "result": "", "status": "failed"}
            )

# --- API endpoint cho edit milestone ---
@app.post("/api/edit_milestone", response_model=TimelineResponse)
async def edit_milestone_api(request_data: EditMilestoneRequest):
    """
    API endpoint cho việc chỉnh sửa mốc thời gian trong timeline
    """
    try:
        # Khởi tạo DirectMCPTimeline
        timeline = DirectMCPTimeline()
        
        # Gọi phương thức edit_milestone
        result = await timeline.edit_milestone(
            topic=request_data.topic,
            milestone_marker=request_data.milestone_marker,
            new_content=request_data.new_content
        )
        
        # Đóng kết nối
        await timeline.close()
        
        return {
            "success": True,
            "result": result,
            "error": None,
            "status": "completed"
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "result": None,
            "error": str(e),
            "status": "failed"
        }

# --- API endpoint cho add milestone ---
@app.post("/api/add_milestone", response_model=TimelineResponse)
async def add_milestone_api(request_data: AddMilestoneRequest):
    """
    API endpoint cho việc thêm mốc thời gian mới vào timeline
    """
    try:
        # Khởi tạo DirectMCPTimeline
        timeline = DirectMCPTimeline()
        
        # Tạo content từ title và content
        full_content = f"{request_data.title}\n\n{request_data.content}"
        
        # Gọi phương thức add_new_milestone
        result = await timeline.add_new_milestone(
            topic=request_data.topic,
            time_marker=request_data.time_marker,
            title=request_data.title,
            content=request_data.content
        )
        
        # Đóng kết nối
        await timeline.close()
        
        return {
            "success": True,
            "result": result,
            "error": None,
            "status": "completed"
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "result": None,
            "error": str(e),
            "status": "failed"
        }

# --- API endpoint cho edit section ---
@app.post("/api/edit_section", response_model=TimelineResponse)
async def edit_section_api(request_data: EditSectionRequest):
    """
    API endpoint cho việc chỉnh sửa phần cụ thể trong timeline
    """
    try:
        # Khởi tạo DirectMCPTimeline
        timeline = DirectMCPTimeline()
        
        # Gọi phương thức edit_timeline_content
        result = await timeline.edit_timeline_content(
            topic=request_data.topic,
            section_to_edit=request_data.section,
            new_content=request_data.content,
            edit_type=request_data.edit_type
        )
        
        # Đóng kết nối
        await timeline.close()
        
        return {
            "success": True,
            "result": result,
            "error": None,
            "status": "completed"
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "result": None,
            "error": str(e),
            "status": "failed"
        }

# --- API endpoint cho enhance milestone ---
@app.post("/api/enhance_milestone", response_model=EnhanceMilestoneResponse)
async def enhance_milestone_api(request_data: EnhanceMilestoneRequest):
    """
    API endpoint cho việc cải thiện nội dung mốc thời gian
    """
    try:
        # Khởi tạo DirectMCPTimeline
        timeline = DirectMCPTimeline()
        
        # Xác định loại cải thiện
        enhance_type = request_data.enhance_type
        
        # Tạo prompt dựa trên loại cải thiện
        if enhance_type == "more_details":
            prompt = f"""
            Hãy cải thiện và bổ sung thêm chi tiết cho nội dung mốc thời gian sau đây:
            
            Chủ đề: {request_data.topic}
            Thời gian: {request_data.time_marker}
            Tiêu đề: {request_data.title}
            
            Nội dung hiện tại:
            {request_data.content}
            
            Yêu cầu:
            1. Bổ sung thêm chi tiết cụ thể về sự kiện
            2. Thêm thông tin về tác động, hậu quả hoặc ý nghĩa của sự kiện
            3. Thêm số liệu thống kê hoặc dữ liệu cụ thể nếu có
            4. Giữ nguyên cấu trúc và định dạng ban đầu
            5. KHÔNG thay đổi thông tin chính xác đã có
            
            Trả về nội dung đã cải thiện, KHÔNG bao gồm tiêu đề.
            """
        elif enhance_type == "add_sources":
            prompt = f"""
            Hãy bổ sung thêm nguồn thông tin cho nội dung mốc thời gian sau đây:
            
            Chủ đề: {request_data.topic}
            Thời gian: {request_data.time_marker}
            Tiêu đề: {request_data.title}
            
            Nội dung hiện tại:
            {request_data.content}
            
            Yêu cầu:
            1. Thêm trích dẫn từ các nguồn đáng tin cậy
            2. Bổ sung ý kiến chuyên gia hoặc nhân chứng nếu phù hợp
            3. Thêm thông tin về nguồn gốc dữ liệu hoặc thông tin
            4. Giữ nguyên cấu trúc và định dạng ban đầu
            5. KHÔNG thay đổi thông tin chính xác đã có
            
            Trả về nội dung đã cải thiện, KHÔNG bao gồm tiêu đề.
            """
        elif enhance_type == "fact_check":
            prompt = f"""
            Hãy kiểm tra sự kiện và làm rõ thông tin trong nội dung mốc thời gian sau đây:
            
            Chủ đề: {request_data.topic}
            Thời gian: {request_data.time_marker}
            Tiêu đề: {request_data.title}
            
            Nội dung hiện tại:
            {request_data.content}
            
            Yêu cầu:
            1. Kiểm tra và làm rõ các thông tin mơ hồ hoặc không chính xác
            2. Đảm bảo tính nhất quán về thời gian và sự kiện
            3. Loại bỏ nội dung thiếu căn cứ hoặc sai sự thật
            4. Giữ nguyên cấu trúc và định dạng ban đầu
            5. KHÔNG thêm thông tin không liên quan
            
            Trả về nội dung đã cải thiện, KHÔNG bao gồm tiêu đề.
            """
        else:
            prompt = f"""
            Hãy cải thiện nội dung mốc thời gian sau đây:
            
            Chủ đề: {request_data.topic}
            Thời gian: {request_data.time_marker}
            Tiêu đề: {request_data.title}
            
            Nội dung hiện tại:
            {request_data.content}
            
            Yêu cầu:
            1. Cải thiện cách diễn đạt và cấu trúc văn bản
            2. Đảm bảo nội dung đầy đủ và chính xác
            3. Giữ nguyên cấu trúc và định dạng ban đầu
            4. KHÔNG thay đổi thông tin chính xác đã có
            
            Trả về nội dung đã cải thiện, KHÔNG bao gồm tiêu đề.
            """
        
        # Gọi LLM để cải thiện nội dung
        enhanced_content = await timeline.agent.llm.ainvoke([
            {"role": "system", "content": "Bạn là chuyên gia viết nội dung lịch sử và timeline. Nhiệm vụ của bạn là cải thiện nội dung mốc thời gian dựa trên yêu cầu cụ thể. Hãy đảm bảo nội dung đầy đủ, chính xác và có tính thuyết phục cao."},
            {"role": "user", "content": prompt}
        ])
        
        # Đóng kết nối
        await timeline.close()
        
        return {
            "success": True,
            "enhanced_content": enhanced_content.content,
            "error": None
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "enhanced_content": "",
            "error": str(e)
        }

# --- API endpoint cho refresh milestone với get_big_story ---
@app.post("/api/refresh_milestone", response_model=RefreshMilestoneResponse)
async def refresh_milestone_api(request_data: RefreshMilestoneRequest):
    """
    API endpoint cho việc làm mới nội dung mốc thời gian bằng cách sử dụng get_big_story để tìm kiếm thông tin
    và cập nhật nội dung dựa trên tiêu đề và chủ đề
    
    Request body example:
    {
        "topic": "Vụ bê bối kẹo KERA",
        "time_marker": "Tháng 11",
        "title": "Ra mắt sản phẩm Kera",
        "content": "Nội dung mốc hiện tại"
    }
    """
    try:
        # Khởi tạo DirectMCPTimeline
        timeline = DirectMCPTimeline()
        
        try:
            # Gọi phương thức refresh_milestone
            refreshed_content = await timeline.refresh_milestone_with_search(
                topic=request_data.topic,
                time_marker=request_data.time_marker,
                title=request_data.title,
                current_content=request_data.content
            )
            
            return {
                "success": True,
                "refreshed_content": refreshed_content,
                "error": None
            }
        finally:
            # Đóng kết nối
            await timeline.close()
                
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "refreshed_content": "",
            "error": str(e)
        }

# --- API endpoint cho refresh và render timeline ---
@app.post("/api/refresh_and_render_timeline", response_model=TimelineResponse)
async def refresh_and_render_timeline_api(request_data: RefreshMilestoneRequest):
    """
    API endpoint cho việc làm mới một mốc thời gian và sau đó render lại toàn bộ timeline
    
    Request body example:
    {
        "topic": "Vụ bê bối kẹo KERA",
        "time_marker": "Tháng 11",
        "title": "Ra mắt sản phẩm Kera",
        "content": "Nội dung mốc hiện tại"
    }
    """
    with tracer.start_as_current_span("refresh_and_render_timeline") as span:
        send_log_to_loki(
            "Bắt đầu làm mới và render lại timeline",
            {
                "topic": request_data.topic,
                "time_marker": request_data.time_marker,
                "title": request_data.title
            }
        )
        try:
            # Khởi tạo DirectMCPTimeline
            timeline = DirectMCPTimeline()
            
            try:
                # 1. Làm mới nội dung mốc thời gian với get_big_story
                refreshed_content = await timeline.refresh_milestone_with_search(
                    topic=request_data.topic,
                    time_marker=request_data.time_marker,
                    title=request_data.title,
                    current_content=request_data.content
                )
                
                send_log_to_loki(
                    "Hoàn thành làm mới nội dung mốc thời gian",
                    {
                        "topic": request_data.topic,
                        "time_marker": request_data.time_marker,
                        "title": request_data.title,
                        "content_length": len(refreshed_content)
                    }
                )
                
                # 2. Cập nhật mốc thời gian trong timeline
                milestone_marker = f"**[{request_data.time_marker}]**: {request_data.title}"
                updated_timeline = await timeline.edit_milestone(
                    topic=request_data.topic,
                    milestone_marker=milestone_marker,
                    new_content=refreshed_content
                )
                
                send_log_to_loki(
                    "Hoàn thành làm mới và render lại timeline",
                    {
                        "topic": request_data.topic,
                        "time_marker": request_data.time_marker,
                        "title": request_data.title
                    }
                )
                
                # 3. Trả về timeline đã cập nhật
                return {
                    "success": True,
                    "result": updated_timeline,
                    "error": None,
                    "status": "completed"
                }
            finally:
                # Đóng kết nối
                await timeline.close()
                    
        except Exception as e:
            import traceback
            traceback.print_exc()
            send_log_to_loki(
                "Lỗi khi làm mới và render lại timeline",
                {
                    "topic": request_data.topic,
                    "time_marker": request_data.time_marker,
                    "title": request_data.title,
                    "error": str(e)
                }
            )
            return {
                "success": False,
                "result": "",
                "error": str(e),
                "status": "failed"
            }

# --- Main function để chạy app ---
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)